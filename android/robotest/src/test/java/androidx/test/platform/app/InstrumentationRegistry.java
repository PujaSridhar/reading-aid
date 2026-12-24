// Minimal stand-in for the androidx.test class of the same name (that library is only on
// Google's Maven, which is out of reach here). Covers only what Robolectric calls for this test.
package androidx.test.platform.app;
import android.app.Instrumentation; import android.os.Bundle;
public final class InstrumentationRegistry {
    private static Instrumentation inst; private static Bundle args = new Bundle();
    public static void registerInstance(Instrumentation i, Bundle a) { inst = i; args = a == null ? new Bundle() : a; }
    public static Instrumentation getInstrumentation() { return inst; }
    public static Bundle getArguments() { return args; }
}
