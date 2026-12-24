// Minimal stand-in for the androidx.test class of the same name (that library is only on
// Google's Maven, which is out of reach here). Covers only what Robolectric calls for this test.
package androidx.test.runner.lifecycle;
public final class ApplicationLifecycleMonitorRegistry {
    private static ApplicationLifecycleMonitor m;
    public static void registerInstance(ApplicationLifecycleMonitor x) { m = x; }
    public static ApplicationLifecycleMonitor getInstance() { return m; }
}
