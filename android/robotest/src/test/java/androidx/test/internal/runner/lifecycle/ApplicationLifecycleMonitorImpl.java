// Minimal stand-in for the androidx.test class of the same name (that library is only on
// Google's Maven, which is out of reach here). Covers only what Robolectric calls for this test.
package androidx.test.internal.runner.lifecycle;
import android.app.Application; import androidx.test.runner.lifecycle.*;
public class ApplicationLifecycleMonitorImpl implements ApplicationLifecycleMonitor {
    public void signalLifecycleChange(Application app, ApplicationStage stage) {}
}
