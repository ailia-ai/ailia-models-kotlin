package jp.axinc.ailia_kotlin

import android.content.res.Resources
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Spinner

enum class QuantizationMode(val label: Int) {
    NONE(R.string.quantization_none),
    INT8(R.string.quantization_int8);

    companion object {
        // Speech / Voice 1.8 only accept INT8 on AUTO or CPU (0). The UI lists explicit environments.
        const val CPU_ENV_ID = 0
    }
}

internal val Spinner.quantizationMode: QuantizationMode
    get() = QuantizationMode.values().getOrNull(selectedItemPosition) ?: QuantizationMode.NONE

/** Precompiled NPU packages use their own precision, even when their auxiliary graphs use CPU. */
internal fun Spinner.resetQuantizationIfUnsupported(envId: Int, npu: Boolean) {
    if (npu || envId != QuantizationMode.CPU_ENV_ID) setSelection(QuantizationMode.NONE.ordinal)
}

/** Preserve the mode when Voice Agent rebinds labels after a language change. */
internal fun Spinner.setupQuantization(strings: Resources, onChange: (QuantizationMode) -> Unit) {
    var previous = quantizationMode
    onItemSelectedListener = null
    adapter = ArrayAdapter(context, android.R.layout.simple_spinner_item,
        QuantizationMode.values().map { strings.getString(it.label) }).apply {
        setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
    }
    setSelection(previous.ordinal, false)
    onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
        override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
            val mode = QuantizationMode.values()[position]
            if (mode != previous) {
                previous = mode
                onChange(mode)
            }
        }
        override fun onNothingSelected(parent: AdapterView<*>?) = Unit
    }
}
