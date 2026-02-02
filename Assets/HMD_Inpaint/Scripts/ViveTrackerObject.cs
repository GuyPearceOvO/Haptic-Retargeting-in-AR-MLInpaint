using UnityEngine;
using Valve.VR;

/// <summary>
/// Tracks a GameObject using a VIVE Tracker.
/// Use this to track physical objects (e.g., cubes) in the real world.
/// Designed to work alongside MovementController for multi-tracker setups.
/// </summary>
public class ViveTrackerObject : MonoBehaviour
{
    [Header("Tracker Settings")]
    [Tooltip("Device index of the VIVE Tracker (-1 = auto-detect)")]
    public int trackerDeviceIndex = -1;

    [Tooltip("If auto-detect is enabled, specify which tracker to use (0 = first, 1 = second, etc.)")]
    [Range(0, 3)]
    public int trackerNumber = 1;  // Default to second tracker (for cube)

    [Header("Coordinate Calibration")]
    [Tooltip("Reference transform for Quest coordinate system (e.g., CenterEyeAnchor)")]
    public Transform questReferenceTransform;

    [Tooltip("Enable coordinate system calibration between SteamVR and Quest")]
    public bool useCoordinateCalibration = false;  // Space Calibrator handles this

    [Header("Manual Offset")]
    [Tooltip("Position offset for fine-tuning (applied after calibration)")]
    public Vector3 positionOffset = Vector3.zero;

    [Tooltip("Rotation offset for fine-tuning (Euler angles)")]
    public Vector3 rotationOffset = Vector3.zero;

    [Tooltip("Force rotation to always be (0, 0, 0) - ignore Tracker rotation")]
    public bool forceZeroRotation = false;

    [Header("Debug")]
    [Tooltip("Show debug GUI with position info")]
    public bool showDebugGUI = false;

    [Tooltip("Show calibration GUI")]
    public bool showCalibrationGUI = false;

    // Calibration state
    private bool isCalibrated = false;
    private Vector3 calibrationTrackerPos;
    private Vector3 calibrationQuestHeadPos;
    private Quaternion calibrationRotation = Quaternion.identity;

    // OpenVR state
    private TrackedDevicePose_t[] trackerPoses = new TrackedDevicePose_t[OpenVR.k_unMaxTrackedDeviceCount];
    private bool openVRInitialized = false;

    // Debug info
    [SerializeField] private Vector3 debugRawPosition;
    [SerializeField] private Vector3 debugFinalPosition;
    [SerializeField] private string debugTrackerSerial = "";

    private void Start()
    {
        InitializeOpenVR();

        // Auto-detect tracker if not set
        if (trackerDeviceIndex == -1)
        {
            trackerDeviceIndex = FindViveTracker(trackerNumber);
            if (trackerDeviceIndex == -1)
            {
                Debug.LogWarning($"ViveTrackerObject [{name}]: No VIVE Tracker found for trackerNumber={trackerNumber}");
            }
            else
            {
                debugTrackerSerial = GetTrackerSerial(trackerDeviceIndex);
                Debug.Log($"ViveTrackerObject [{name}]: Auto-detected Tracker at device index {trackerDeviceIndex} (Serial: {debugTrackerSerial})");
            }
        }
    }

    private void Update()
    {
        if (!openVRInitialized || OpenVR.System == null)
        {
            return;
        }

        if (trackerDeviceIndex == -1 || trackerDeviceIndex >= trackerPoses.Length)
        {
            return;
        }

        // Get tracker pose from SteamVR
        OpenVR.System.GetDeviceToAbsoluteTrackingPose(ETrackingUniverseOrigin.TrackingUniverseStanding, 0, trackerPoses);

        var pose = trackerPoses[trackerDeviceIndex];
        if (!pose.bPoseIsValid)
        {
            return;
        }

        // Convert OpenVR matrix to Unity Transform
        var rigidTransform = new SteamVR_Utils.RigidTransform(pose.mDeviceToAbsoluteTracking);
        Vector3 steamVRPosition = rigidTransform.pos;
        Quaternion steamVRRotation = rigidTransform.rot;

        debugRawPosition = steamVRPosition;

        Vector3 finalPosition;
        Quaternion finalRotation;

        if (useCoordinateCalibration && isCalibrated)
        {
            // Apply calibration: transform from SteamVR space to Quest space
            Vector3 relativePos = steamVRPosition - calibrationTrackerPos;
            finalPosition = calibrationQuestHeadPos + calibrationRotation * relativePos + positionOffset;

            Quaternion rotOffset = Quaternion.Euler(rotationOffset);
            finalRotation = calibrationRotation * steamVRRotation * rotOffset;
        }
        else
        {
            // No calibration - use raw position with manual offset
            // Space Calibrator handles coordinate transformation automatically
            finalPosition = steamVRPosition + positionOffset;
            Quaternion rotOffset = Quaternion.Euler(rotationOffset);
            finalRotation = steamVRRotation * rotOffset;
        }

        transform.position = finalPosition;

        // Apply rotation: force zero if enabled, otherwise use calculated rotation
        if (forceZeroRotation)
        {
            transform.rotation = Quaternion.identity;  // (0, 0, 0)
        }
        else
        {
            transform.rotation = finalRotation;
        }

        debugFinalPosition = finalPosition;
    }

    /// <summary>
    /// Calibrate this tracker to the Quest coordinate system.
    /// Note: If using Space Calibrator, this is usually not needed.
    /// </summary>
    public void Calibrate()
    {
        if (!openVRInitialized || OpenVR.System == null)
        {
            Debug.LogWarning($"ViveTrackerObject [{name}]: Cannot calibrate - OpenVR not initialized!");
            return;
        }

        if (questReferenceTransform == null)
        {
            Debug.LogWarning($"ViveTrackerObject [{name}]: Cannot calibrate - questReferenceTransform not assigned!");
            return;
        }

        if (trackerDeviceIndex == -1)
        {
            Debug.LogWarning($"ViveTrackerObject [{name}]: Cannot calibrate - no tracker found!");
            return;
        }

        // Get current tracker position from SteamVR
        OpenVR.System.GetDeviceToAbsoluteTrackingPose(ETrackingUniverseOrigin.TrackingUniverseStanding, 0, trackerPoses);

        var pose = trackerPoses[trackerDeviceIndex];
        if (!pose.bPoseIsValid)
        {
            Debug.LogWarning($"ViveTrackerObject [{name}]: Cannot calibrate - tracker pose invalid!");
            return;
        }

        var rigidTransform = new SteamVR_Utils.RigidTransform(pose.mDeviceToAbsoluteTracking);

        // Store calibration data
        calibrationTrackerPos = rigidTransform.pos;
        calibrationQuestHeadPos = questReferenceTransform.position;
        calibrationRotation = Quaternion.identity;

        isCalibrated = true;

        Debug.Log($"ViveTrackerObject [{name}]: Calibrated!");
        Debug.Log($"  SteamVR Tracker Pos: {calibrationTrackerPos}");
        Debug.Log($"  Quest Head Pos: {calibrationQuestHeadPos}");
    }

    /// <summary>
    /// Reset calibration.
    /// </summary>
    public void ResetCalibration()
    {
        isCalibrated = false;
        calibrationTrackerPos = Vector3.zero;
        calibrationQuestHeadPos = Vector3.zero;
        calibrationRotation = Quaternion.identity;
        Debug.Log($"ViveTrackerObject [{name}]: Calibration reset.");
    }

    private bool InitializeOpenVR()
    {
        if (openVRInitialized && OpenVR.System != null)
        {
            return true;
        }

        if (OpenVR.System == null)
        {
            EVRInitError error = EVRInitError.None;
            OpenVR.Init(ref error, EVRApplicationType.VRApplication_Background);

            if (error != EVRInitError.None)
            {
                Debug.LogError($"ViveTrackerObject [{name}]: Failed to initialize OpenVR: {error}");
                return false;
            }

            Debug.Log($"ViveTrackerObject [{name}]: OpenVR initialized successfully.");
        }

        openVRInitialized = true;
        return true;
    }

    private int FindViveTracker(int trackerNumber)
    {
        if (OpenVR.System == null) return -1;

        int foundCount = 0;
        for (uint i = 0; i < OpenVR.k_unMaxTrackedDeviceCount; i++)
        {
            var deviceClass = OpenVR.System.GetTrackedDeviceClass(i);

            if (deviceClass == ETrackedDeviceClass.GenericTracker)
            {
                if (foundCount == trackerNumber)
                {
                    string serial = GetTrackerSerial((int)i);
                    Debug.Log($"ViveTrackerObject [{name}]: Found Tracker #{trackerNumber} at device index {i} (Serial: {serial})");
                    return (int)i;
                }
                foundCount++;
            }
        }

        return -1;
    }

    private string GetTrackerSerial(int deviceIndex)
    {
        if (OpenVR.System == null || deviceIndex < 0)
        {
            return "Unknown";
        }

        var error = ETrackedPropertyError.TrackedProp_Success;
        var capacity = OpenVR.System.GetStringTrackedDeviceProperty((uint)deviceIndex,
            ETrackedDeviceProperty.Prop_SerialNumber_String, null, 0, ref error);

        if (capacity > 1)
        {
            var result = new System.Text.StringBuilder((int)capacity);
            OpenVR.System.GetStringTrackedDeviceProperty((uint)deviceIndex,
                ETrackedDeviceProperty.Prop_SerialNumber_String, result, capacity, ref error);
            return result.ToString();
        }

        return "Unknown";
    }

    private void OnDestroy()
    {
        // Note: Don't shutdown OpenVR here if other scripts are using it
        // Let MovementController handle OpenVR shutdown
    }

}
