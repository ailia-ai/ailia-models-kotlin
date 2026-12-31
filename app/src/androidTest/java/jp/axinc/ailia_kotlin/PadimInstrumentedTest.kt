package jp.axinc.ailia_kotlin

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.os.SystemClock
import android.util.Log
import android.widget.Button
import android.widget.Spinner
import android.widget.TextView
import androidx.core.content.ContextCompat
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import axip.ailia.Ailia
import axip.ailia.AiliaModel
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class PadimInstrumentedTest {
    @Test fun cameraControlsExcludeNpu() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            for (model in PadimBackbone.values()) {
                scenario.onActivity { activity ->
                    activity.selectModel(MainActivity.AlgorithmType.PADIM)
                    val backbone = activity.findViewById<Spinner>(R.id.padimBackbone)
                    assertTrue(backbone.isShown)
                    assertEquals(model.displayName, backbone.getItemAtPosition(model.ordinal))
                    val backend = activity.findViewById<Spinner>(R.id.padimBackend)
                    assertTrue(backend.isShown && backend.count > 0)
                    for (i in 0 until backend.count) {
                        assertFalse(QnnSupport.isNpuEnvironmentName(backend.getItemAtPosition(i).toString()))
                    }
                    assertFalse(activity.findViewById<Button>(R.id.padimStop).isEnabled)
                    activity.onSupportNavigateUp()
                }
            }
        }
    }

    @Test fun liveCamera() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue(args.getString("padimCamera") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        assumeTrue(ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED)
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            fun await(condition: (MainActivity) -> Boolean) {
                val until = SystemClock.elapsedRealtime() + 90_000
                do {
                    var ready = false
                    scenario.onActivity { ready = condition(it) }
                    if (ready) return
                    SystemClock.sleep(100)
                } while (SystemClock.elapsedRealtime() < until)
                scenario.onActivity { throw AssertionError(it.findViewById<TextView>(R.id.padimStatus).text) }
            }
            for (model in PadimBackbone.values()) {
                scenario.onActivity {
                    it.selectModel(MainActivity.AlgorithmType.PADIM)
                    it.findViewById<Spinner>(R.id.padimBackbone).setSelection(model.ordinal)
                    it.findViewById<Button>(R.id.padimStart).performClick()
                }
                await {
                    val button = it.findViewById<Button>(R.id.padimStart)
                    button.isEnabled && button.text == it.getString(R.string.padim_record)
                }
                val started = SystemClock.elapsedRealtime()
                scenario.onActivity { it.findViewById<Button>(R.id.padimStart).performClick() }
                await {
                    it.findViewById<TextView>(R.id.padimThresholdLabel).isShown &&
                        it.findViewById<TextView>(R.id.padimStatus).text.endsWith("ms")
                }
                val elapsed = SystemClock.elapsedRealtime() - started
                assertTrue(elapsed >= 5000)
                Log.i("PaDiM", "$model live detection ready after ${elapsed}ms")
                scenario.onActivity {
                    it.findViewById<Button>(R.id.padimStart).performClick()
                    it.findViewById<Button>(R.id.padimStop).performClick()
                    assertEquals(it.getString(R.string.padim_idle), it.findViewById<TextView>(R.id.padimStatus).text)
                    it.onSupportNavigateUp()
                }
            }
        }
    }

    @Test fun resnet18() = detect(PadimBackbone.RESNET18)
    @Test fun wideResnet50() = detect(PadimBackbone.WIDE)

    private fun detect(backbone: PadimBackbone) {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val directory = ModelDownloader.modelDirectory(context)
        assumeTrue(directory.resolve(backbone.file).isFile && directory.resolve(backbone.file + ".prototxt").isFile)
        System.loadLibrary("ailia")
        Ailia.SetTemporaryCachePath(context.cacheDir.absolutePath)
        val envs = AiliaModel.getEnvironments().filter(AiliaPadimSample::supports)
        assertTrue(envs.none { QnnSupport.isNpuEnvironmentName(it.name) })
        val envName = InstrumentationRegistry.getArguments().getString("padimEnv", "CPU")
        val env = envs.first { it.name.contains(envName, ignoreCase = true) }
        val size = AiliaPadimSample.SIZE
        fun frame(offset: Int, defect: Boolean = false): Bitmap {
            val image = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(image)
            canvas.drawColor(Color.rgb(160 + offset, 170 + offset, 180 + offset))
            val paint = Paint().apply { color = Color.DKGRAY }
            canvas.drawCircle(112f, 112f, 76f, paint)
            if (defect) {
                paint.color = Color.YELLOW
                canvas.drawRect(70f, 75f, 112f, 116f, paint)
            }
            return image
        }
        AiliaPadimSample(directory, backbone).use { sample ->
            sample.open(env)
            val started = System.nanoTime()
            val refs = List(PadimCapture.COUNT) { sample.features(frame(it % 7 - 3)) }
            assertEquals(backbone.dimensions, refs.first().sumOf { it.channels })
            val distribution = PadimDistribution(refs)
            val trained = System.nanoTime()
            val normal = distribution.score(sample.features(frame(0))).maxOrNull()!!
            val damaged = frame(0, true)
            val map = distribution.score(sample.features(damaged))
            val peak = map.maxOrNull()!!
            val elapsed = (System.nanoTime() - trained) / 2_000_000
            Log.i("PaDiM", "$backbone ${env.name} fit=${(trained - started) / 1_000_000}ms " +
                "frame=${elapsed}ms normal=$normal threshold=${distribution.threshold} defect=$peak")
            assertTrue(normal < distribution.threshold)
            assertTrue(peak.isFinite() && peak > distribution.threshold)
            val original = damaged.copy(Bitmap.Config.ARGB_8888, false)
            AiliaPadimSample.overlay(damaged, map, distribution.threshold)
            assertFalse(damaged.sameAs(original))
        }
    }
}
