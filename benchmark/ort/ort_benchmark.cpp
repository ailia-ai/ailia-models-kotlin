// YOLOX-S and Detic inference benchmark with ONNX Runtime on Android.
//
// ort_benchmark <yolox_s|detic> <cpu|npu> <threads> <runs>
//
// Reads <model>.onnx and the inputs written by prepare_inputs.py from the current
// directory. One warm-up call is followed by the timed calls. Writes the outputs of the
// last call and a JSON file with the times to out/.
#include <onnxruntime_cxx_api.h>
#include <onnxruntime_session_options_config_keys.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// Detic: with every supported operator on the NPU the session fails at the first
// inference. This list leaves only the convolutions to the NPU, which was the fastest
// configuration that ran correctly.
constexpr const char* kDeticCpuOps =
    "Gemm,MatMul,Attention,QAttention,FusedMatMul,Transpose,Reshape,Add,Sub,Mul,Div,"
    "LayerNormalization,Softmax,Slice,Pad,MaxPool,AveragePool,Resize,Concat,Expand,Cast,"
    "Gather,ReduceMean,ReduceMax,Relu,Sigmoid,Tanh,Squeeze,Unsqueeze,GridSample,RoiAlign";

template <typename T>
std::vector<T> ReadFile(const std::string& path, size_t count) {
  std::vector<T> data(count);
  std::ifstream file(path, std::ios::binary);
  if (!file.read(reinterpret_cast<char*>(data.data()), count * sizeof(T)) || file.peek() != EOF)
    throw std::runtime_error("Unexpected size or missing file: " + path);
  return data;
}

size_t ElementSize(ONNXTensorElementDataType type) {
  switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: return 1;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return 4;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return 8;
    default: throw std::runtime_error("Unsupported output type");
  }
}

void Run(const std::string& model, const std::string& device, int threads, int runs) {
  const bool detic = model == "detic";
  const bool npu = device == "npu";
  Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "ort_benchmark");

  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(threads);  // 0: ONNX Runtime default
  options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
  options.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
  if (detic) {
    options.AddFreeDimensionOverrideByName("h", 600);
    options.AddFreeDimensionOverrideByName("w", 800);
  }
  if (npu) {
    env.RegisterExecutionProviderLibrary("neuropilot", "./libonnxruntime_providers_neuropilot.so");
    std::vector<Ort::ConstEpDevice> devices;
    for (const auto& ep : env.GetEpDevices())
      if (std::string(ep.EpName()) == "NeuroPilotExecutionProvider") devices.push_back(ep);
    if (devices.empty()) throw std::runtime_error("NeuroPilot execution provider unavailable");
    std::unordered_map<std::string, std::string> flags = {
        {"NEURON_FLAG_USE_FP16", "1"}, {"NEURON_FLAG_CPU_DISABLED", "1"}};
    if (detic) {
      flags["NEURON_FLAG_FORCE_SKIP_OPS_STRING"] = kDeticCpuOps;
      flags["NEURON_FLAG_COMPUTE_LIGHT_MIN_NODES"] = "0";
    }
    options.AppendExecutionProvider_V2(env, devices, flags);
  }
  Ort::Session session(env, (model + ".onnx").c_str(), options);

  std::map<std::string, size_t> nodes;
  for (const auto& subgraph : session.GetEpGraphAssignmentInfo())
    nodes[subgraph.GetEpName()] += subgraph.GetNodes().size();

  const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const std::vector<int64_t> image_shape = detic ? std::vector<int64_t>{1, 3, 600, 800}
                                                 : std::vector<int64_t>{1, 3, 640, 640};
  const std::vector<int64_t> size_shape = {2};
  auto image = ReadFile<float>(model + "_image.bin", image_shape[1] * image_shape[2] * image_shape[3]);
  std::vector<int64_t> image_size;
  std::vector<const char*> input_names = {detic ? "img" : "images"};
  std::vector<Ort::Value> inputs;
  inputs.push_back(Ort::Value::CreateTensor<float>(memory, image.data(), image.size(),
                                                   image_shape.data(), image_shape.size()));
  if (detic) {
    image_size = ReadFile<int64_t>("detic_im_hw.bin", 2);
    input_names.push_back("im_hw");
    inputs.push_back(Ort::Value::CreateTensor<int64_t>(memory, image_size.data(), image_size.size(),
                                                       size_shape.data(), size_shape.size()));
  }
  const auto output_strings = session.GetOutputNames();
  std::vector<const char*> output_names;
  for (const auto& name : output_strings) output_names.push_back(name.c_str());

  std::vector<Ort::Value> outputs;
  std::vector<double> times;
  for (int i = 0; i <= runs; i++) {
    const auto start = std::chrono::steady_clock::now();
    auto result = session.Run(Ort::RunOptions{nullptr}, input_names.data(), inputs.data(), inputs.size(),
                              output_names.data(), output_names.size());
    const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
    if (i > 0) times.push_back(elapsed.count());  // the first call is the warm-up
    outputs = std::move(result);
  }

  const std::string prefix = "out/" + model + "-" + device + "-t" + std::to_string(threads);
  for (size_t i = 0; i < outputs.size(); i++) {
    const auto info = outputs[i].GetTensorTypeAndShapeInfo();
    std::ofstream file(prefix + "." + output_strings[i] + ".bin", std::ios::binary);
    file.write(static_cast<const char*>(outputs[i].GetTensorRawData()),
               info.GetElementCount() * ElementSize(info.GetElementType()));
  }

  double total = 0;
  for (double t : times) total += t;
  std::ofstream json(prefix + ".json");
  json << "{\"model\": \"" << model << "\", \"device\": \"" << device << "\", \"threads\": " << threads
       << ", \"onnxruntime\": \"" << Ort::GetVersionString() << "\", \"nodes\": {";
  const char* separator = "";
  for (const auto& [name, count] : nodes) {
    json << separator << "\"" << name << "\": " << count;
    separator = ", ";
  }
  json << "}, \"mean_ms\": " << total / times.size() << ", \"times_ms\": [";
  separator = "";
  for (double t : times) {
    json << separator << t;
    separator = ", ";
  }
  json << "]}\n";
  if (!json.flush()) throw std::runtime_error("Cannot write " + prefix + ".json");
  std::printf("%s %s threads=%d mean=%.1f ms\n", model.c_str(), device.c_str(), threads, total / times.size());
}

}  // namespace

int main(int argc, char** argv) {
  const std::string model = argc > 1 ? argv[1] : "", device = argc > 2 ? argv[2] : "";
  const int threads = argc > 3 ? std::atoi(argv[3]) : -1, runs = argc > 4 ? std::atoi(argv[4]) : 0;
  if ((model != "yolox_s" && model != "detic") || (device != "cpu" && device != "npu") || threads < 0 || runs < 1) {
    std::fprintf(stderr, "usage: ort_benchmark <yolox_s|detic> <cpu|npu> <threads (0: default)> <runs>\n");
    return 2;
  }
  try {
    Run(model, device, threads, runs);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
