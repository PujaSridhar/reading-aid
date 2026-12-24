// Minimal stand-in for the androidx.test class of the same name (that library is only on
// Google's Maven, which is out of reach here). Covers only what Robolectric calls for this test.
package androidx.test.internal.runner.lifecycle;
import android.app.Activity; import androidx.test.runner.lifecycle.*;
import java.util.concurrent.CopyOnWriteArrayList;
public class ActivityLifecycleMonitorImpl implements ActivityLifecycleMonitor {
    private final CopyOnWriteArrayList<ActivityLifecycleCallback> cbs = new CopyOnWriteArrayList<>();
    public void addLifecycleCallback(ActivityLifecycleCallback cb) { cbs.add(cb); }
    public void removeLifecycleCallback(ActivityLifecycleCallback cb) { cbs.remove(cb); }
    public void signalLifecycleChange(Stage stage, Activity a) { for (ActivityLifecycleCallback cb : cbs) cb.onActivityLifecycleChanged(a, stage); }
}
