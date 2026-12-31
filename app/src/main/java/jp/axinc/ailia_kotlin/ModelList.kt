package jp.axinc.ailia_kotlin

import android.view.View
import android.view.ViewGroup
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.widget.SearchView
import androidx.core.view.ViewCompat
import androidx.core.view.isVisible
import jp.axinc.ailia_kotlin.MainActivity.AlgorithmType

/** Keep the model configuration with its row so filtering or reordering cannot change the selection. */
internal class ModelEntry(
    val name: String,
    val variant: String? = null,
    detail: String? = variant,
    val supportsTflite: Boolean = false,
    val configure: () -> Unit = {},
) {
    val title = if (detail == null) name else "$name ($detail)"
    val searchText = listOfNotNull(
        title,
        variant?.takeIf { it != detail },
        if (supportsTflite) "ONNX TFLite" else null,
    ).joinToString(" ")
}

internal fun MainActivity.setupModelList(
    entries: (AlgorithmType) -> List<ModelEntry>,
    open: (AlgorithmType, ModelEntry) -> Unit,
) {
    val items = findViewById<ViewGroup>(R.id.modelListItems)
    items.removeAllViews()
    val scroll = findViewById<ScrollView>(R.id.modelListScroll)
    val search = findViewById<SearchView>(R.id.modelSearch)
    val empty = findViewById<View>(R.id.modelNoResults)
    val categories = AlgorithmType.values().filterNot { it == AlgorithmType.SETTINGS }
        .groupBy(::modelCategory).toSortedMap(String.CASE_INSENSITIVE_ORDER)
    val modelOrder = compareBy<ModelEntry> { it.name.lowercase() }
        .thenBy { it.variant.orEmpty().lowercase() }
    val rows = mutableListOf<Pair<View, String>>()
    val headings = mutableMapOf<View, List<View>>()

    fun addHeading(label: String, subcategory: Boolean): View {
        val layout = if (subcategory) R.layout.model_list_subheading else R.layout.model_list_heading
        val heading = layoutInflater.inflate(layout, items, false)
        val text = heading.findViewById<TextView>(if (subcategory) R.id.modelSubcategory else R.id.modelCategory)
        text.text = label
        ViewCompat.setAccessibilityHeading(text, true)
        items.addView(heading)
        return heading
    }

    for ((category, algorithms) in categories) {
        val nested = algorithms.size > 1
        val heading = addHeading(category, subcategory = false)
        val categoryRows = mutableListOf<View>()
        // groupBy preserves AlgorithmType order within Language Models: LLM, VLM, ALM, ToolUse.
        for (algorithm in algorithms) {
            val subheading = if (nested) addHeading(algorithm.label, subcategory = true) else null
            val featureRows = entries(algorithm).sortedWith(modelOrder).map { model ->
                val row = layoutInflater.inflate(R.layout.model_list_item, items, false)
                row.tag = algorithm
                row.findViewById<TextView>(R.id.modelName).apply {
                    text = model.name
                    val indent = if (nested) R.dimen.model_subcategory_indent else R.dimen.model_indent
                    setPaddingRelative(resources.getDimensionPixelSize(indent), 0, 0, 0)
                }
                row.findViewById<TextView>(R.id.modelVariant).apply {
                    text = model.variant
                    isVisible = model.variant != null
                }
                row.setOnClickListener { open(algorithm, model) }
                items.addView(row)
                rows.add(row to "$category ${algorithm.label} ${model.searchText}")
                row
            }
            if (subheading != null) headings[subheading] = featureRows
            categoryRows.addAll(featureRows)
        }
        headings[heading] = categoryRows
    }

    fun filter(text: String) {
        val terms = text.trim().split(Regex("\\s+"))
        for ((row, label) in rows) {
            row.isVisible = terms.all { label.contains(it, ignoreCase = true) }
        }
        for ((heading, children) in headings) {
            heading.isVisible = children.any { it.isVisible }
        }
        empty.isVisible = rows.none { it.first.isVisible }
    }

    filter(search.query.toString())
    search.setOnQueryTextListener(object : SearchView.OnQueryTextListener {
        override fun onQueryTextChange(text: String): Boolean {
            filter(text)
            scroll.scrollTo(0, 0)
            return true
        }

        override fun onQueryTextSubmit(text: String): Boolean {
            search.clearFocus()
            return true
        }
    })
}
