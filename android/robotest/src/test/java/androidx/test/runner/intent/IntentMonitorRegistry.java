// Minimal stand-in for the androidx.test class of the same name (that library is only on
// Google's Maven, which is out of reach here). Covers only what Robolectric calls for this test.
package androidx.test.runner.intent;
public final class IntentMonitorRegistry {
    private static IntentMonitor m;
    public static void registerInstance(IntentMonitor x) { m = x; }
    public static IntentMonitor getInstance() { return m; }
}
