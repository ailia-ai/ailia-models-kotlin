package jp.axinc.ailia_kotlin

import android.content.Context
import android.util.AttributeSet
import android.widget.ScrollView

/** Follow streamed text until the reader scrolls back. Only a new turn resumes following. */
class VoiceAgentTranscriptView(context: Context, attrs: AttributeSet) : ScrollView(context, attrs) {
    private var followLatest = true

    fun beginTurn() {
        followLatest = true
    }

    override fun onScrollChanged(x: Int, y: Int, oldX: Int, oldY: Int) {
        super.onScrollChanged(x, y, oldX, oldY)
        // Ignore layout adjustments and the bounce back from overscrolling the bottom.
        if (!isInLayout && y < oldY && canScrollVertically(1)) followLatest = false
    }

    override fun onLayout(changed: Boolean, left: Int, top: Int, right: Int, bottom: Int) {
        super.onLayout(changed, left, top, right, bottom)
        if (!followLatest) return
        val content = getChildAt(0) ?: return
        scrollTo(0, (content.bottom - height + paddingBottom).coerceAtLeast(0))
    }
}
