#!/bin/bash
# Build ort_benchmark, run it on a connected MediaTek phone and save the results.
#
# ANDROID_NDK=<ndk> AILIA_MODELS=<ailia-models> ORT_AAR=<extracted onnxruntime-android aar> \
#   NEUROPILOT_EP=<extracted onnxruntime-ep-neuropilot> ./run.sh [adb serial]
#
# See README.md for the files to download. RUNS (default 10) sets the number of timed calls.
set -euo pipefail
cd "$(dirname "$0")"
: "${ANDROID_NDK:?}" "${AILIA_MODELS:?}" "${ORT_AAR:?}" "${NEUROPILOT_EP:?}"
runs=${RUNS:-10}
adb=(adb); [ $# -gt 0 ] && adb+=(-s "$1")
prop() { "${adb[@]}" shell getprop "$1" | tr -d '\r'; }

work=$(mktemp -d)
device_dir=$("${adb[@]}" shell mktemp -d /data/local/tmp/ort-benchmark.XXXXXX | tr -d '\r')
case "$device_dir" in /data/local/tmp/ort-benchmark.??????) ;; *) echo "mktemp failed on the device" >&2; exit 1;; esac
trap 'rm -rf "$work"; "${adb[@]}" shell rm -rf "$device_dir"' EXIT

"$(echo "$ANDROID_NDK"/toolchains/llvm/prebuilt/*/bin)/aarch64-linux-android29-clang++" \
  -std=c++17 -O2 -Wall -static-libstdc++ -I"$ORT_AAR/headers" ort_benchmark.cpp \
  -L"$ORT_AAR/jni/arm64-v8a" -lonnxruntime -o "$work/ort_benchmark"
python3 prepare_inputs.py "$AILIA_MODELS" "$work"

"${adb[@]}" push "$work"/* "$ORT_AAR/jni/arm64-v8a/libonnxruntime.so" "$NEUROPILOT_EP"/*.so "$device_dir/" >/dev/null
"${adb[@]}" push "$AILIA_MODELS/object_detection/yolox/yolox_s.opt.onnx" "$device_dir/yolox_s.onnx" >/dev/null
"${adb[@]}" push "$AILIA_MODELS/object_detection/detic/Detic_C2_SwinB_896_4x_IN-21K+COCO_lvis_op16.onnx" "$device_dir/detic.onnx" >/dev/null
"${adb[@]}" shell mkdir "$device_dir/out"

for model in yolox_s detic; do
  # 8 threads, as the ailia SDK uses with MULTITHREAD_AUTO on this SoC, and the ONNX Runtime default (0)
  for config in "cpu 8" "npu 8" "cpu 0"; do
    "${adb[@]}" shell "cd $device_dir && LD_LIBRARY_PATH=. ./ort_benchmark $model $config $runs 2>$model.log || { tail -5 $model.log; exit 1; }"
  done
done

"${adb[@]}" pull "$device_dir/out" "$work/" >/dev/null
soc=$(prop ro.soc.model)
python3 summarize.py "$work/out" "$(echo "$soc" | tr '[:upper:]' '[:lower:]')" \
  "$(prop ro.product.manufacturer) $(prop ro.product.model)" "$(prop ro.soc.manufacturer) $soc" "$(prop ro.build.version.release)"
