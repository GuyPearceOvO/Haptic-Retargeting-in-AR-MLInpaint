using UnityEngine;
using HR_Toolkit;

/// <summary>
/// Manages on-demand Inpainting activation for Experiment 4.
///
/// Purpose:
/// - Before Space (No Redirection): Show IR feed WITH hands visible (bypass inpainting)
/// - After Space (With Redirection): Show IR feed WITHOUT hands (inpainting active)
///
/// Workflow:
/// 1. Initial state: Sender ON, Inpainting OFF (bypass) → IR feed with hands visible
/// 2. Press Space → Redirection starts → Inpainting ON → Hands removed from IR feed
/// 3. Redirection ends → Inpainting OFF (bypass) → IR feed with hands visible again
///
/// Implementation:
/// - Frame sender is always enabled (to continuously show IR feed)
/// - Server-side bypass flag controls whether inpainting is applied
/// - flags=1: bypass (return original image, hands visible)
/// - flags=0: inpainting (remove hands)
///
/// Usage:
/// 1. Add this script to the same GameObject as RedirectionManager
/// 2. Assign references in Inspector (will auto-detect if not assigned)
/// 3. Script automatically listens to RedirectionManager events
/// </summary>
public class InpaintingToggleManager : MonoBehaviour
{
    [Header("References (Auto-detected if not assigned)")]
    [Tooltip("RedirectionManager to listen for target changes")]
    public RedirectionManager redirectionManager;

    [Tooltip("PassthroughFrameSender for System A (if using Passthrough)")]
    public PassthroughFrameSender passthroughSender;

    [Tooltip("UltraleapFrameSender for System B (if using Ultraleap)")]
    public UltraleapFrameSender ultraleapSender;

    [Tooltip("PassthroughFrameReceiver (receives inpainted frames)")]
    public PassthroughFrameReceiver frameReceiver;

    [Header("Behavior Settings")]
    [Tooltip("Enable Inpainting only when redirection is active")]
    public bool autoToggleInpainting = false;  // Disabled for manual testing

    [Tooltip("Initial state of Inpainting on scene start (false = bypass, hands visible)")]
    public bool inpaintingEnabledOnStart = false;

    [Header("Manual Control (for testing)")]
    [Tooltip("Key to manually toggle Inpainting (for debugging)")]
    public KeyCode manualToggleKey = KeyCode.Space;  // Changed to Space for easier testing

    [Tooltip("Allow manual toggle even when auto-toggle is enabled")]
    public bool allowManualOverride = true;

    [Header("Debug")]
    [Tooltip("Show current Inpainting state in GUI")]
    public bool showDebugGUI = false;  // Disabled for experiments

    [Tooltip("Log state changes to console")]
    public bool logStateChanges = true;

    private bool isInpaintingEnabled = false;
    private bool isInitialized = false;

    void Awake()
    {
        // Auto-detect senders early
        if (ultraleapSender == null)
        {
            ultraleapSender = FindObjectOfType<UltraleapFrameSender>();
        }

        if (passthroughSender == null)
        {
            passthroughSender = FindObjectOfType<PassthroughFrameSender>();
        }

        // Debug: Log sender detection status
        Debug.Log($"[InpaintingToggleManager] Awake: UltraleapSender={(ultraleapSender != null ? "Found" : "NOT FOUND")}");
        if (ultraleapSender != null)
        {
            Debug.Log($"[InpaintingToggleManager] Awake: UltraleapSender.enabled={ultraleapSender.enabled}");
        }

        // Note: We no longer disable senders in Awake.
        // Instead, we use the bypass flag to control whether inpainting is applied.
        // Senders should remain enabled to continuously show IR feed.

        // IMPORTANT: Ensure sender is enabled to show IR feed
        if (ultraleapSender != null)
        {
            if (!ultraleapSender.enabled)
            {
                ultraleapSender.enabled = true;
                Debug.Log("[InpaintingToggleManager] Awake: Enabled UltraleapFrameSender (was disabled)");
            }

            // Set initial bypass state
            if (!inpaintingEnabledOnStart)
            {
                ultraleapSender.BypassInpainting = true;  // Start with hands visible
                Debug.Log("[InpaintingToggleManager] Awake: Set UltraleapFrameSender to bypass mode (hands visible)");
            }
        }
    }

    void Start()
    {
        // Auto-detect RedirectionManager if not assigned
        if (redirectionManager == null)
        {
            redirectionManager = RedirectionManager.instance;
            if (redirectionManager == null)
            {
                redirectionManager = FindObjectOfType<RedirectionManager>();
            }
        }

        if (redirectionManager == null)
        {
            Debug.LogError("[InpaintingToggleManager] RedirectionManager not found! Please assign it in the inspector.");
            enabled = false;
            return;
        }

        // Auto-detect Inpainting components if not assigned
        AutoDetectComponents();

        // CRITICAL: Set initial state BEFORE any other initialization
        // This ensures senders are disabled from the start if needed
        SetInpainting(inpaintingEnabledOnStart);

        isInitialized = true;

        if (logStateChanges)
        {
            Debug.Log($"[InpaintingToggleManager] Initialized. AutoToggle={autoToggleInpainting}, InitialState={inpaintingEnabledOnStart}");
        }
    }

    void Update()
    {
        if (!isInitialized) return;

        // Manual toggle (for debugging)
        if (allowManualOverride && Input.GetKeyDown(manualToggleKey))
        {
            ToggleInpainting();
        }

        // Auto-toggle based on RedirectionManager state
        if (autoToggleInpainting)
        {
            UpdateInpaintingState();
        }
    }

    /// <summary>
    /// Update Inpainting state based on RedirectionManager target
    /// </summary>
    private void UpdateInpaintingState()
    {
        if (redirectionManager == null) return;

        // Check if redirection is active
        bool shouldBeEnabled = redirectionManager.target != null;

        // Only change state if needed (avoid redundant enable/disable calls)
        if (shouldBeEnabled != isInpaintingEnabled)
        {
            SetInpainting(shouldBeEnabled);
        }
    }

    /// <summary>
    /// Manually toggle Inpainting on/off
    /// </summary>
    public void ToggleInpainting()
    {
        SetInpainting(!isInpaintingEnabled);
    }

    /// <summary>
    /// Explicitly set Inpainting state
    /// </summary>
    /// <param name="enabled">True to enable Inpainting (remove hands), false to bypass (show hands)</param>
    public void SetInpainting(bool enabled)
    {
        isInpaintingEnabled = enabled;

        // Control inpainting via bypass flag on UltraleapFrameSender
        // bypass = true means hands visible (no inpainting)
        // bypass = false means hands removed (inpainting active)
        if (ultraleapSender != null)
        {
            ultraleapSender.BypassInpainting = !enabled;
        }

        // Note: Senders remain enabled to continuously show IR feed
        // The bypass flag controls whether the server applies inpainting

        if (logStateChanges)
        {
            string mode = enabled ? "INPAINTING (hands removed)" : "BYPASS (hands visible)";
            Debug.Log($"[InpaintingToggleManager] Mode: {mode}");
            LogComponentStates();
        }
    }

    /// <summary>
    /// Auto-detect Inpainting components in the scene
    /// </summary>
    private void AutoDetectComponents()
    {
        if (passthroughSender == null)
        {
            passthroughSender = FindObjectOfType<PassthroughFrameSender>();
        }

        if (ultraleapSender == null)
        {
            ultraleapSender = FindObjectOfType<UltraleapFrameSender>();
        }

        if (frameReceiver == null)
        {
            frameReceiver = FindObjectOfType<PassthroughFrameReceiver>();
        }

        if (logStateChanges)
        {
            Debug.Log($"[InpaintingToggleManager] Component detection:");
            Debug.Log($"  PassthroughSender: {(passthroughSender != null ? "Found" : "Not Found")}");
            Debug.Log($"  UltraleapSender: {(ultraleapSender != null ? "Found" : "Not Found")}");
            Debug.Log($"  FrameReceiver: {(frameReceiver != null ? "Found" : "Not Found")}");
        }
    }

    /// <summary>
    /// Log current state of all components
    /// </summary>
    private void LogComponentStates()
    {
        if (passthroughSender != null)
        {
            Debug.Log($"  PassthroughSender.enabled = {passthroughSender.enabled}");
        }

        if (ultraleapSender != null)
        {
            Debug.Log($"  UltraleapSender.enabled = {ultraleapSender.enabled}, BypassInpainting = {ultraleapSender.BypassInpainting}");
        }

        if (frameReceiver != null)
        {
            Debug.Log($"  FrameReceiver.enabled = {frameReceiver.enabled}");
        }
    }

    void OnGUI()
    {
        if (!showDebugGUI || !isInitialized) return;

        GUILayout.BeginArea(new Rect(10, 420, 450, 300));

        GUIStyle boxStyle = new GUIStyle(GUI.skin.box);
        GUILayout.BeginVertical(boxStyle);

        GUILayout.Label("<b>=== Inpainting Toggle Manager ===</b>",
            new GUIStyle(GUI.skin.label) { richText = true, fontSize = 14 });

        GUILayout.Space(5);

        // Show current mode
        string modeText = autoToggleInpainting ? "Auto (follows RedirectionManager)" : "Manual";
        GUILayout.Label($"<b>Mode:</b> {modeText}",
            new GUIStyle(GUI.skin.label) { richText = true });

        // Show current state
        if (isInpaintingEnabled)
        {
            GUI.color = Color.green;
            GUILayout.Label("<b>STATUS: INPAINTING ON</b>",
                new GUIStyle(GUI.skin.label) { richText = true, fontSize = 16 });
            GUI.color = Color.white;
            GUILayout.Label("(Hands removed from IR feed)");
        }
        else
        {
            GUI.color = Color.cyan;
            GUILayout.Label("<b>STATUS: BYPASS MODE</b>",
                new GUIStyle(GUI.skin.label) { richText = true, fontSize = 16 });
            GUI.color = Color.white;
            GUILayout.Label("(Hands visible in IR feed)");
        }

        GUILayout.Space(10);

        // Show redirection state
        if (redirectionManager != null)
        {
            bool hasTarget = redirectionManager.target != null;
            GUILayout.Label($"Redirection: {(hasTarget ? "ACTIVE" : "OFF")}");
            if (hasTarget)
            {
                GUILayout.Label($"Target: {redirectionManager.target.gameObject.name}");
            }
        }

        GUILayout.Space(10);

        // Component status
        GUILayout.Label("<b>Components:</b>", new GUIStyle(GUI.skin.label) { richText = true });
        if (ultraleapSender != null)
        {
            GUI.color = ultraleapSender.enabled ? Color.green : Color.gray;
            string bypassStatus = ultraleapSender.BypassInpainting ? "BYPASS" : "INPAINT";
            GUILayout.Label($"• UltraleapSender: {(ultraleapSender.enabled ? "ON" : "OFF")} [{bypassStatus}]");
        }
        if (passthroughSender != null)
        {
            GUI.color = passthroughSender.enabled ? Color.green : Color.gray;
            GUILayout.Label($"• PassthroughSender: {(passthroughSender.enabled ? "ON" : "OFF")}");
        }
        GUI.color = Color.white;

        GUILayout.Space(10);

        // Manual toggle button
        if (allowManualOverride)
        {
            GUILayout.Label($"Manual Toggle Key: {manualToggleKey}");
            string buttonText = isInpaintingEnabled ? "Switch to BYPASS (show hands)" : "Switch to INPAINT (remove hands)";
            if (GUILayout.Button(buttonText, GUILayout.Height(40)))
            {
                ToggleInpainting();
            }
        }

        GUILayout.EndVertical();
        GUILayout.EndArea();
    }

    /// <summary>
    /// Public getter for Inpainting state
    /// </summary>
    public bool IsInpaintingEnabled
    {
        get { return isInpaintingEnabled; }
    }

    /// <summary>
    /// Force enable Inpainting (useful for external scripts)
    /// </summary>
    public void EnableInpainting()
    {
        SetInpainting(true);
    }

    /// <summary>
    /// Force disable Inpainting (useful for external scripts)
    /// </summary>
    public void DisableInpainting()
    {
        SetInpainting(false);
    }
}
