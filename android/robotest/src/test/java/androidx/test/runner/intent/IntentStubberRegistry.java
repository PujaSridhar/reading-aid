// Minimal stand-in for the androidx.test class of the same name (that library is only on
// Google's Maven, which is out of reach here). Covers only what Robolectric calls for this test.
package androidx.test.runner.intent;
public final class IntentStubberRegistry {
    public static boolean isLoaded() { return false; }
    public static IntentStubber getInstance() { return null; }
}
