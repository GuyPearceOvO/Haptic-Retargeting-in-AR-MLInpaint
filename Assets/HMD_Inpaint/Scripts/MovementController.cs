#define VR
using System;
using HR_Toolkit;
using Leap;
using UnityEngine;
using Valve.VR;


public class MovementController : MonoBehaviour
{
    public enum Movement
    {
        Mouse,
        Leap,  // Legacy (requires #if Leap)
        VR,
        Ultraleap,  // New: Uses Ultraleap SDK 7.x
        ViveTracker  // VIVE Tracker 3.0 via SteamVR
    }

    [HideInInspector] public GameObject trackedHand;

    [HideInInspector] public LeapServiceProvider leapServiceProvider;

    [HideInInspector] public Chirality trackedChirality = Chirality.Right;

    [HideInInspector] public Vector3 ultraleapPositionOffset = Vector3.zero;

    [HideInInspector, Range(0.1f, 10.0f)] public float ultraleapScaleMultiplier = 1.0f;

    [HideInInspector] public bool useRawPosition = false;

    [HideInInspector] public Transform scaleReferencePoint;

    [Header("VIVE Tracker Settings")]
    [Tooltip("Position offset for VIVE Tracker (to align with Quest 3 coordinate system)")]
    public Vector3 viveTrackerPositionOffset = Vector3.zero;

    [Tooltip("Rotation offset for VIVE Tracker (Euler angles)")]
    public Vector3 viveTrackerRotationOffset = Vector3.zero;

    [Tooltip("Position scale for VIVE Tracker movement (1.0 = real distance, >1.0 = larger movement)")]
    [Range(0.1f, 3.0f)]
    public float viveTrackerPositionScale = 1.0f;

    [Tooltip("Speed multiplier for virtual hand tracking (1.0 = normal, >1.0 = faster, <1.0 = slower)")]
    [Range(0.1f, 2.0f)]
    public float viveTrackerSpeedMultiplier = 1.0f;

    [Tooltip("Device index of the VIVE Tracker (-1 = auto-detect)")]
    public int viveTrackerDeviceIndex = -1;

    [Header("VIVE Tracker Coordinate Calibration")]
    [Tooltip("Reference transform for Quest coordinate system (e.g., CenterEyeAnchor)")]
    public Transform questReferenceTransform;

    [Tooltip("Enable coordinate system calibration between SteamVR and Quest")]
    [HideInInspector] public bool useCoordinateCalibration = false;

    [Tooltip("Show VIVE Tracker calibration GUI")]
    [HideInInspector] public bool showViveTrackerCalibrationGUI = true;

    // Calibration state - stores the offset between SteamVR and Quest coordinate systems
    private bool isCalibrated = false;
    private Vector3 calibrationOffset = Vector3.zero;  // SteamVR origin in Quest space
    private Quaternion calibrationRotation = Quaternion.identity;  // Rotation from SteamVR to Quest
    private Vector3 calibrationTrackerPos;  // Tracker position at calibration time (SteamVR space)
    private Vector3 calibrationQuestHeadPos;  // Quest head position at calibration time

    // Tracker scaling reference (SteamVR space)
    private bool hasViveTrackerInitialPosition = false;
    private Vector3 viveTrackerInitialPosition;

    [Header("Debug")]
    [Tooltip("Show debug GUI with position info")]
    [HideInInspector] public bool showDebugGUI = false;

    [SerializeField] private Vector3 debugRawPosition;
    [SerializeField] private Vector3 debugScaledPosition;
    [SerializeField] private Vector3 debugInitialPosition;
    [SerializeField] private Vector3 debugTotalDisplacement;

    // 用于移动距离缩放的初始位置
    private Vector3 initialPalmPosition;
    private bool hasInitialPosition = false;

    // VIVE Tracker variables
    private TrackedDevicePose_t[] trackerPoses = new TrackedDevicePose_t[OpenVR.k_unMaxTrackedDeviceCount];
    private bool openVRInitialized = false;

    [HideInInspector] public Movement currentMovement;
    
    [HideInInspector] public float speed = 10.0f;
    [HideInInspector] public float mouseWheelSpeed = 10.0f;
    [HideInInspector] public float rotationSpeed = 100.0f;

    private GameObject virtualHand;
    private GameObject realHand;
    private GameObject obj;
    private GameObject body;
    private Rigidbody rb;

    public void Init(GameObject obj)
    {
        this.obj = obj;
        this.virtualHand = RedirectionManager.instance.virtualHand;
        this.realHand = RedirectionManager.instance.realHand;
        this.body = RedirectionManager.instance.body;

        if (body.GetComponent<Rigidbody>() != null) rb = body.GetComponent<Rigidbody>();

    }

    public void MoveHand()
    {
        this.currentMovement = RedirectionManager.instance.movement;
        switch (currentMovement)
        {
            case Movement.Mouse:
                if (!Input.GetMouseButton(0)) return;

                this.speed = RedirectionManager.instance.speed;
                this.mouseWheelSpeed = RedirectionManager.instance.mouseWheelSpeed;

                var translationZ = Input.GetAxis("Mouse Y") * speed;
                var translationX = Input.GetAxis("Mouse X") * speed;
                var translationY = Input.GetAxis("Mouse ScrollWheel") * mouseWheelSpeed;

                translationZ *= Time.deltaTime;
                translationX *= Time.deltaTime;
                translationY *= Time.deltaTime;
        
                obj.transform.Translate(translationX, translationY, translationZ);
                break;
            //case Movement.AutoPilot:
                //virtualHand.transform.rotation = RedirectionManager.instance.realHand.transform.rotation;
                //break;
            case Movement.VR:
                // activate movement of vr hand
                // realHand.transform.parent = trackedHand.transform;
                // realHand.transform.position = Vector3.zero;
                realHand.transform.position = trackedHand.transform.position;
                realHand.transform.rotation = trackedHand.transform.rotation;
                
                // Apply speed multiplier to virtual hand
                Vector3 targetPosition = realHand.transform.position;
                if (viveTrackerSpeedMultiplier < 1.0f)
                {
                    // Slower: interpolate towards target
                    virtualHand.transform.position = Vector3.Lerp(
                        virtualHand.transform.position,
                        targetPosition,
                        viveTrackerSpeedMultiplier
                    );
                }
                else if (viveTrackerSpeedMultiplier > 1.0f)
                {
                    // Faster: extrapolate beyond target
                    Vector3 currentPos = virtualHand.transform.position;
                    Vector3 direction = targetPosition - currentPos;
                    virtualHand.transform.position = currentPos + direction * viveTrackerSpeedMultiplier;
                }
                else
                {
                    // Normal: direct assignment
                    virtualHand.transform.position = targetPosition;
                }
                
                virtualHand.transform.rotation = realHand.transform.rotation;
                break;
            case Movement.Ultraleap:
                // Ultraleap SDK 7.x: Get hand tracking data from LeapServiceProvider
                if (leapServiceProvider == null)
                {
                    Debug.LogWarning("MovementController: LeapServiceProvider is not assigned!");
                    break;
                }

                Frame frame = leapServiceProvider.CurrentFrame;
                if (frame == null || frame.Hands.Count == 0)
                {
                    // No hands detected, reset initial position for next detection
                    hasInitialPosition = false;
                    break;
                }

                // Find the hand matching trackedChirality
                Hand targetHand = null;
                foreach (var hand in frame.Hands)
                {
                    if ((trackedChirality == Chirality.Right && !hand.IsLeft) ||
                        (trackedChirality == Chirality.Left && hand.IsLeft))
                    {
                        targetHand = hand;
                        break;
                    }
                }

                if (targetHand != null)
                {
                    // Get palm position and rotation
                    // Note: LeapXRServiceProvider already transforms to Unity world coordinates
                    Vector3 rawPalmPosition = targetHand.PalmPosition;
                    debugRawPosition = rawPalmPosition;

                    Quaternion palmRotation = targetHand.Rotation;

                    Vector3 finalPosition;

                    if (useRawPosition)
                    {
                        // Bypass all scaling - use raw Ultraleap position directly
                        finalPosition = rawPalmPosition + ultraleapPositionOffset;
                        debugScaledPosition = finalPosition;
                    }
                    else
                    {
                        // Initialize initial position on first detection
                        if (!hasInitialPosition)
                        {
                            initialPalmPosition = rawPalmPosition;
                            hasInitialPosition = true;
                            debugInitialPosition = initialPalmPosition;
                        }

                        // Calculate scaled position based on movement from initial position
                        Vector3 totalDisplacement = rawPalmPosition - initialPalmPosition;
                        debugTotalDisplacement = totalDisplacement;

                        Vector3 scaledPosition = initialPalmPosition + totalDisplacement * ultraleapScaleMultiplier;

                        // Apply offset
                        finalPosition = scaledPosition + ultraleapPositionOffset;
                        debugScaledPosition = finalPosition;
                    }

                    realHand.transform.position = finalPosition;
                    realHand.transform.rotation = palmRotation;
                    // Note: Do NOT update virtualHand here - RedirectionManager handles it
                }
                break;
            case Movement.Leap:
                // works only if the Leap Motion Unity Package is installed!
                // if you want to use the Leap Motion Setup, please uncomment the first line where leap is defined. If you are aware
                // of a more elegant way to include this, feel free to send us a mail
#if Leap
                if (trackedHand.GetComponent<CapsuleHand>().GetLeapHand().GetPalmPose() == null) break;
                obj.transform.position = trackedHand.GetComponent<CapsuleHand>().GetLeapHand().GetPalmPose().position;
#endif
                break;
            case Movement.ViveTracker:
                // VIVE Tracker 3.0: Get tracking data from OpenVR
                if (!InitializeOpenVR())
                {
                    Debug.LogWarning("MovementController: OpenVR not initialized! Make sure SteamVR is running.");
                    break;
                }

                // Auto-detect tracker if device index not set
                if (viveTrackerDeviceIndex == -1)
                {
                    viveTrackerDeviceIndex = FindViveTracker();
                    if (viveTrackerDeviceIndex == -1)
                    {
                        Debug.LogWarning("MovementController: No VIVE Tracker found!");
                        break;
                    }
                }

                // Get tracker pose from SteamVR
                OpenVR.System.GetDeviceToAbsoluteTrackingPose(ETrackingUniverseOrigin.TrackingUniverseStanding, 0, trackerPoses);

                if (viveTrackerDeviceIndex < trackerPoses.Length)
                {
                    var pose = trackerPoses[viveTrackerDeviceIndex];

                    if (pose.bPoseIsValid)
                    {
                        // Convert OpenVR matrix to Unity Transform (SteamVR world coordinates)
                        var rigidTransform = new SteamVR_Utils.RigidTransform(pose.mDeviceToAbsoluteTracking);
                        Vector3 steamVRPosition = rigidTransform.pos;
                        Quaternion steamVRRotation = rigidTransform.rot;

                        // Debug: raw SteamVR position
                        debugRawPosition = steamVRPosition;

                        if (!hasViveTrackerInitialPosition)
                        {
                            viveTrackerInitialPosition = steamVRPosition;
                            hasViveTrackerInitialPosition = true;
                        }

                        // Space Calibrator already aligns SteamVR to Quest; skip secondary calibration.
                        Vector3 scaledSteamVRPosition = viveTrackerInitialPosition +
                            (steamVRPosition - viveTrackerInitialPosition) * viveTrackerPositionScale;
                        Vector3 finalPosition = scaledSteamVRPosition + viveTrackerPositionOffset;
                        Quaternion rotOffset = Quaternion.Euler(viveTrackerRotationOffset);
                        Quaternion finalRotation = steamVRRotation * rotOffset;

                        // Apply speed multiplier to match perceived tracking speed.
                        Vector3 trackerTargetPosition = finalPosition;
                        if (viveTrackerSpeedMultiplier < 1.0f)
                        {
                            realHand.transform.position = Vector3.Lerp(
                                realHand.transform.position,
                                trackerTargetPosition,
                                viveTrackerSpeedMultiplier
                            );
                        }
                        else if (viveTrackerSpeedMultiplier > 1.0f)
                        {
                            Vector3 currentPos = realHand.transform.position;
                            Vector3 direction = trackerTargetPosition - currentPos;
                            realHand.transform.position = currentPos + direction * viveTrackerSpeedMultiplier;
                        }
                        else
                        {
                            realHand.transform.position = trackerTargetPosition;
                        }

                        realHand.transform.rotation = finalRotation;

                        // Debug info
                        debugScaledPosition = finalPosition;
                    }
                }
                break;
        }
    }

    public void MoveBody()
    {
        var bodySpeed = .5f;
        var rotSpeed = .5f;
        Vector3 pos = body.transform.position;
        Transform rot = body.transform;
 
        // movement
        if (Input.GetKey ("w")) {
            pos.z += bodySpeed * Time.deltaTime;
        }
        if (Input.GetKey ("s")) {
            pos.z -= bodySpeed * Time.deltaTime;
        }
        if (Input.GetKey ("d")) {
            pos.x += bodySpeed * Time.deltaTime;
        }
        if (Input.GetKey ("a")) {
            pos.x -= bodySpeed * Time.deltaTime;
        }
        
        // rotation
        if (Input.GetKey("q"))
        {
            rot.RotateAround(pos, Vector3.up, -rotSpeed);
        }
        if (Input.GetKey("e"))
        {
            rot.RotateAround(pos, Vector3.up, rotSpeed);
        }
        
             
 
        body.transform.position = pos;
    }
    

    public void GenerateRandomPath()
    {
        // TODO
        throw new NotImplementedException();
    }

    /// <summary>
    /// Reset the initial position for movement scaling.
    /// Call this to recalibrate the hand position.
    /// </summary>
    public void ResetInitialPosition()
    {
        hasInitialPosition = false;
    }

    /// <summary>
    /// Calibrate VIVE Tracker coordinate system to Quest coordinate system.
    /// Call this when the tracker is at a known position relative to the Quest headset.
    /// Typically: hold the tracker at the same position as your head, then calibrate.
    /// </summary>
    public void CalibrateViveTracker()
    {
        if (currentMovement != Movement.ViveTracker)
        {
            Debug.LogWarning("MovementController: Cannot calibrate - not in ViveTracker mode!");
            return;
        }

        if (!openVRInitialized || OpenVR.System == null)
        {
            Debug.LogWarning("MovementController: Cannot calibrate - OpenVR not initialized!");
            return;
        }

        if (questReferenceTransform == null)
        {
            Debug.LogWarning("MovementController: Cannot calibrate - questReferenceTransform not assigned! Please assign CenterEyeAnchor.");
            return;
        }

        // Get current tracker position from SteamVR
        OpenVR.System.GetDeviceToAbsoluteTrackingPose(ETrackingUniverseOrigin.TrackingUniverseStanding, 0, trackerPoses);

        if (viveTrackerDeviceIndex >= 0 && viveTrackerDeviceIndex < trackerPoses.Length)
        {
            var pose = trackerPoses[viveTrackerDeviceIndex];
            if (pose.bPoseIsValid)
            {
                var rigidTransform = new SteamVR_Utils.RigidTransform(pose.mDeviceToAbsoluteTracking);

                // Store calibration data
                calibrationTrackerPos = rigidTransform.pos;
                calibrationQuestHeadPos = questReferenceTransform.position;

                // Calculate rotation offset (assuming both systems have Y-up)
                // For now, assume no rotation offset - can be extended if needed
                calibrationRotation = Quaternion.identity;

                isCalibrated = true;

                Debug.Log($"MovementController: VIVE Tracker calibrated!");
                Debug.Log($"  SteamVR Tracker Pos: {calibrationTrackerPos}");
                Debug.Log($"  Quest Head Pos: {calibrationQuestHeadPos}");
                Debug.Log($"  Offset: {calibrationQuestHeadPos - calibrationTrackerPos}");
            }
            else
            {
                Debug.LogWarning("MovementController: Cannot calibrate - tracker pose invalid!");
            }
        }
        else
        {
            Debug.LogWarning("MovementController: Cannot calibrate - no tracker found!");
        }
    }

    /// <summary>
    /// Reset VIVE Tracker calibration.
    /// </summary>
    public void ResetViveTrackerCalibration()
    {
        isCalibrated = false;
        calibrationOffset = Vector3.zero;
        calibrationRotation = Quaternion.identity;
        Debug.Log("MovementController: VIVE Tracker calibration reset.");
    }

    /// <summary>
    /// Initialize OpenVR if not already initialized.
    /// </summary>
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
                Debug.LogError($"MovementController: Failed to initialize OpenVR: {error}");
                return false;
            }

            Debug.Log("MovementController: OpenVR initialized successfully for VIVE Tracker.");
        }

        openVRInitialized = true;
        return true;
    }

    /// <summary>
    /// Find the first VIVE Tracker device.
    /// </summary>
    private int FindViveTracker()
    {
        if (OpenVR.System == null) return -1;

        for (uint i = 0; i < OpenVR.k_unMaxTrackedDeviceCount; i++)
        {
            var deviceClass = OpenVR.System.GetTrackedDeviceClass(i);

            if (deviceClass == ETrackedDeviceClass.GenericTracker)
            {
                Debug.Log($"MovementController: Found VIVE Tracker at device index {i}");
                return (int)i;
            }
        }

        return -1;
    }

    void OnDestroy()
    {
        // Shutdown OpenVR when this object is destroyed
        if (openVRInitialized && OpenVR.System != null)
        {
            OpenVR.Shutdown();
            openVRInitialized = false;
        }
    }

}
