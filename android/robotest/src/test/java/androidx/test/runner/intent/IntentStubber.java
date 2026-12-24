// Minimal stand-in for the androidx.test class of the same name (that library is only on
// Google's Maven, which is out of reach here). Covers only what Robolectric calls for this test.
package androidx.test.runner.intent;
import android.app.Instrumentation; import android.content.Intent;
public interface IntentStubber { Instrumentation.ActivityResult getActivityResultForIntent(Intent intent); }
