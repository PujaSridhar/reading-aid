// Minimal stand-in for the androidx.test class of the same name (that library is only on
// Google's Maven, which is out of reach here). Covers only what Robolectric calls for this test.
package androidx.test.internal.runner.intent;
import android.content.Intent; import androidx.test.runner.intent.IntentMonitor;
public class IntentMonitorImpl implements IntentMonitor { public void signalIntent(Intent i) {} }
