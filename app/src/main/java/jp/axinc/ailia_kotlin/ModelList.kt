package jp.axinc.ailia_kotlin

import android.view.View
import android.view.ViewGroup
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.widget.SearchView
import androidx.core.view.ViewCompat
import androidx.core.view.isVisible
import androidx.core.widget.TextViewCompat
import jp.axinc.ailia_kotlin.MainActivity.AlgorithmType

/** Keep the model configuration with its row so filtering or reordering cannot change the selection. */
internal class ModelEntry(
    val name: String,
    val variant: String? = null,
    val configure: () -> Unit = {},
) {
    val title = if (variant == null) name else "$name ($variant)"
}

internal fun MainActivity.setupModelList(
    entries: (AlgorithmType) -> List<ModelEntry>,
    open: (AlgorithmType, ModelEntry) -> Unit,
) {
    val items = findViewById<ViewGroup>(R.id.modelListItems)
    val scroll = findViewById<ScrollView>(R.id.modelListScroll)
    val search = findViewById<SearchView>(R.id.modelSearch)
    val empty = findViewById<View>(R.id.modelNoResults)
    val categoryOrder = compareBy<String> { it == AlgorithmType.SETTINGS.label }
        .then(String.CASE_INSENSITIVE_ORDER)
    val categories = AlgorithmType.values().groupBy(::modelCategory).toSortedMap(categoryOrder)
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
        val shortcut = algorithms.singleOrNull() in setOf(AlgorithmType.VOICE_AGENT, AlgorithmType.SETTINGS)
        val heading = if (shortcut) null else addHeading(category, subcategory = false)
        val categoryRows = mutableListOf<View>()
        // groupBy preserves AlgorithmType order within Language Models: LLM, VLM, ALM, ToolUse.
        for (algorithm in algorithms) {
            val subheading = if (nested) addHeading(algorithm.label, subcategory = true) else null
            val featureRows = entries(algorithm).sortedWith(modelOrder).map { model ->
                val row = layoutInflater.inflate(R.layout.model_list_item, items, false)
                row.tag = algorithm
                row.findViewById<TextView>(R.id.modelName).apply {
                    text = model.name
                    if (shortcut) {
                        TextViewCompat.setTextAppearance(this, R.style.ModelCategory)
                    } else {
                        val indent = if (nested) R.dimen.model_subcategory_indent else R.dimen.model_indent
                        setPaddingRelative(resources.getDimensionPixelSize(indent), 0, 0, 0)
                    }
                }
                row.findViewById<TextView>(R.id.modelVariant).apply {
                    text = model.variant
                    isVisible = model.variant != null
                }
                row.setOnClickListener {
                    search.clearFocus()
                    open(algorithm, model)
                }
                items.addView(row)
                rows.add(row to "$category ${algorithm.label} ${model.title}")
                row
            }
            if (subheading != null) headings[subheading] = featureRows
            categoryRows.addAll(featureRows)
        }
        if (heading != null) headings[heading] = categoryRows
    }

    search.setOnQueryTextListener(object : SearchView.OnQueryTextListener {
        override fun onQueryTextChange(text: String): Boolean {
            val terms = text.trim().split(Regex("\\s+"))
            for ((row, label) in rows) {
                row.isVisible = terms.all { label.contains(it, ignoreCase = true) }
            }
            for ((heading, children) in headings) {
                heading.isVisible = children.any { it.isVisible }
            }
            empty.isVisible = rows.none { it.first.isVisible }
            scroll.scrollTo(0, 0)
            return true
        }

        override fun onQueryTextSubmit(text: String): Boolean {
            search.clearFocus()
            return true
        }
    })
}
