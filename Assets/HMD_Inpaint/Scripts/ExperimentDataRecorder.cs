using UnityEngine;
using System.Collections.Generic;
using System.IO;
using System;
using HR_Toolkit;

/// <summary>
/// Records experiment data for Haptic Retargeting Experiment 4.
/// Tracks hand position and cube positions during touch tasks.
///
/// Usage:
/// 1. Set participant number in Inspector
/// 2. Press '1' to start/stop recording for No Redirection task
/// 3. Press '2' to start/stop recording for With Redirection task
/// 4. Data is automatically saved to CSV files
/// </summary>
public class ExperimentDataRecorder : MonoBehaviour
{
    [Header("Participant Info")]
    [Tooltip("Participant ID (e.g., Alice, Bob, P01, P02...)")]
    public string participantID = "P01";

    [Header("Tracking References")]
    [Tooltip("Hand Transform to record (recommended: RedirectionManager.realHand Transform)")]
    public Transform handTracker;

    [Tooltip("Physical cube Transform (static cube can be placed manually in the scene)")]
    public Transform physicalCube;

    [Tooltip("Virtual cube Transform (pick the cube you care about, e.g. VirtualCube(right))")]
    public Transform virtualCube;

    // Backward-compat fields (old CSV format / old scene assignments)
    [HideInInspector] public Transform leftVirtualCube;
    [HideInInspector] public Transform rightVirtualCube;

    [Header("Recording Settings")]
    [Tooltip("Recording frequency (samples per second). 0 = every frame")]
    public float samplingRate = 90f;  // 90 Hz for Quest 3

    [Tooltip("Data save directory (relative to project root)")]
    public string saveDirectory = "ExperimentData";

    [Header("Control Keys")]
    [Tooltip("Key to start/stop Task 1 (No Redirection)")]
    public KeyCode task1Key = KeyCode.Alpha1;

    [Tooltip("Key to start/stop Task 2 (With Redirection)")]
    public KeyCode task2Key = KeyCode.Alpha2;

    [Header("Debug")]
    [Tooltip("Show recording status GUI")]
    public bool showDebugGUI = false;  // Disabled for experiments

    [Tooltip("Log recording events to console")]
    public bool logEvents = true;

    // Recording state
    private bool isRecordingTask1 = false;
    private bool isRecordingTask2 = false;
    private List<DataPoint> currentRecording = new List<DataPoint>();
    private float lastSampleTime = 0f;
    private float sampleInterval;
    private string currentFileName = "";
    private int currentTaskType = 0; // 1 = No Redirection, 2 = With Redirection

    // Data structure
    [System.Serializable]
    private class DataPoint
    {
        public float timestamp;
        public Vector3 handPosition;
        public Vector3 physicalCubePosition;
        public Vector3 virtualCubePosition;
    }

    void Start()
    {
        // Calculate sample interval
        sampleInterval = samplingRate > 0 ? 1f / samplingRate : 0f;

        // Create save directory if it doesn't exist
        string fullPath = Path.Combine(Application.dataPath, "..", saveDirectory);
        if (!Directory.Exists(fullPath))
        {
            Directory.CreateDirectory(fullPath);
            Debug.Log($"[ExperimentDataRecorder] Created directory: {fullPath}");
        }

        // Auto-detect references if not assigned
        AutoDetectReferences();

        // If this scene was set up with the old left/right fields, keep working without requiring manual re-wiring.
        if (virtualCube == null)
        {
            virtualCube = rightVirtualCube != null ? rightVirtualCube : leftVirtualCube;
        }

        if (logEvents)
        {
            Debug.Log($"[ExperimentDataRecorder] Initialized for Participant: {participantID}");
            Debug.Log($"  Press '{task1Key}' to record Task 1 (No Redirection)");
            Debug.Log($"  Press '{task2Key}' to record Task 2 (With Redirection)");
        }
    }

    void Update()
    {
        // Handle Task 1 recording
        if (Input.GetKeyDown(task1Key))
        {
            if (!isRecordingTask1)
            {
                StartRecording(1);
            }
            else
            {
                StopRecording();
            }
        }

        // Handle Task 2 recording
        if (Input.GetKeyDown(task2Key))
        {
            if (!isRecordingTask2)
            {
                StartRecording(2);
            }
            else
            {
                StopRecording();
            }
        }

        // Record data if active
        if (isRecordingTask1 || isRecordingTask2)
        {
            RecordDataPoint();
        }
    }

    /// <summary>
    /// Start recording for a specific task
    /// </summary>
    private void StartRecording(int taskType)
    {
        // Stop any existing recording
        if (isRecordingTask1 || isRecordingTask2)
        {
            Debug.LogWarning("[ExperimentDataRecorder] Already recording! Stop current recording first.");
            return;
        }

        currentTaskType = taskType;
        currentRecording.Clear();
        lastSampleTime = Time.time;

        // Generate filename with participant ID and task type
        string taskName = taskType == 1 ? "NoRedirection" : "WithRedirection";
        string timestamp = DateTime.Now.ToString("yyyy-MM-dd_HH-mm-ss");
        currentFileName = $"{participantID}_{taskName}_{timestamp}.csv";

        if (taskType == 1)
        {
            isRecordingTask1 = true;
        }
        else
        {
            isRecordingTask2 = true;
        }

        if (logEvents)
        {
            Debug.Log($"[ExperimentDataRecorder] Started recording Task {taskType}: {currentFileName}");
        }
    }

    /// <summary>
    /// Stop recording and save data
    /// </summary>
    private void StopRecording()
    {
        if (!isRecordingTask1 && !isRecordingTask2)
        {
            return;
        }

        // Save data to CSV
        SaveToCSV();

        // Reset state
        isRecordingTask1 = false;
        isRecordingTask2 = false;
        currentRecording.Clear();
        currentTaskType = 0;

        if (logEvents)
        {
            Debug.Log($"[ExperimentDataRecorder] Stopped recording and saved: {currentFileName}");
        }
    }

    /// <summary>
    /// Record a single data point
    /// </summary>
    private void RecordDataPoint()
    {
        // Check sampling rate
        if (sampleInterval > 0 && Time.time - lastSampleTime < sampleInterval)
        {
            return;
        }

        lastSampleTime = Time.time;

        // Create data point
        DataPoint point = new DataPoint
        {
            timestamp = Time.time,
            handPosition = handTracker != null ? handTracker.position : Vector3.zero,
            physicalCubePosition = physicalCube != null ? physicalCube.position : Vector3.zero,
            virtualCubePosition = virtualCube != null ? virtualCube.position : Vector3.zero
        };

        currentRecording.Add(point);
    }

    /// <summary>
    /// Save recorded data to CSV file
    /// </summary>
    private void SaveToCSV()
    {
        if (currentRecording.Count == 0)
        {
            Debug.LogWarning("[ExperimentDataRecorder] No data to save!");
            return;
        }

        string fullPath = Path.Combine(Application.dataPath, "..", saveDirectory, currentFileName);

        try
        {
            using (StreamWriter writer = new StreamWriter(fullPath))
            {
                // Write header
                writer.WriteLine("Timestamp,HandX,HandY,HandZ,PhysicalCubeX,PhysicalCubeY,PhysicalCubeZ,VirtualCubeX,VirtualCubeY,VirtualCubeZ");

                // Write data points
                foreach (var point in currentRecording)
                {
                    writer.WriteLine($"{point.timestamp:F4}," +
                        $"{point.handPosition.x:F4},{point.handPosition.y:F4},{point.handPosition.z:F4}," +
                        $"{point.physicalCubePosition.x:F4},{point.physicalCubePosition.y:F4},{point.physicalCubePosition.z:F4}," +
                        $"{point.virtualCubePosition.x:F4},{point.virtualCubePosition.y:F4},{point.virtualCubePosition.z:F4}");
                }
            }

            if (logEvents)
            {
                Debug.Log($"[ExperimentDataRecorder] Saved {currentRecording.Count} data points to: {fullPath}");
            }
        }
        catch (Exception e)
        {
            Debug.LogError($"[ExperimentDataRecorder] Failed to save CSV: {e.Message}");
        }
    }

    /// <summary>
    /// Auto-detect tracking references in the scene
    /// </summary>
    private void AutoDetectReferences()
    {
        if (handTracker == null)
        {
            // Prefer the physically tracked hand used by the redirection system.
            if (RedirectionManager.instance != null && RedirectionManager.instance.realHand != null)
            {
                handTracker = RedirectionManager.instance.realHand.transform;
                Debug.Log($"[ExperimentDataRecorder] Auto-detected hand (RedirectionManager.realHand): {handTracker.name}");
            }
            else
            {
                // Fallback: try MovementController.trackedHand if available.
                var movementController = FindObjectOfType<MovementController>();
                if (movementController != null && movementController.trackedHand != null)
                {
                    handTracker = movementController.trackedHand.transform;
                    Debug.Log($"[ExperimentDataRecorder] Auto-detected hand (MovementController.trackedHand): {handTracker.name}");
                }
            }
        }

        if (physicalCube == null)
        {
            // Prefer a static cube by name (recommended for Experiment 4 when the cube is not tracked).
            var physicalCubeObj = GameObject.Find("PhysicalCube");
            if (physicalCubeObj != null)
            {
                physicalCube = physicalCubeObj.transform;
                Debug.Log($"[ExperimentDataRecorder] Auto-detected physical cube by name: {physicalCube.name}");
            }
            else
            {
                // Fallback: Find ViveTrackerObject with trackerNumber = 1 (legacy tracked-cube workflow).
                var trackers = FindObjectsOfType<ViveTrackerObject>();
                foreach (var tracker in trackers)
                {
                    if (tracker.trackerNumber == 1)
                    {
                        physicalCube = tracker.transform;
                        Debug.Log($"[ExperimentDataRecorder] Auto-detected physical cube (ViveTrackerObject): {physicalCube.name}");
                        break;
                    }
                }
            }
        }

        if (virtualCube == null)
        {
            // Prefer the redirected cube (it has a RedirectionObject component).
            var redirected = FindObjectsOfType<RedirectionObject>();
            foreach (var ro in redirected)
            {
                if (ro != null && ro.name.Contains("VirtualCube") && ro.name.Contains("right"))
                {
                    virtualCube = ro.transform;
                    Debug.Log($"[ExperimentDataRecorder] Auto-detected virtual cube (RedirectionObject): {virtualCube.name}");
                    return;
                }
            }

            // Fallback: find any object named like a virtual cube.
            GameObject[] allObjects = FindObjectsOfType<GameObject>();
            foreach (var obj in allObjects)
            {
                if (obj.name.Contains("VirtualCube") && obj.name.Contains("right"))
                {
                    virtualCube = obj.transform;
                    Debug.Log($"[ExperimentDataRecorder] Auto-detected virtual cube by name: {virtualCube.name}");
                    break;
                }
            }

            // Backward-compat fallback: use the old rightVirtualCube assignment if it exists.
            if (virtualCube == null && rightVirtualCube != null)
            {
                virtualCube = rightVirtualCube;
                Debug.Log($"[ExperimentDataRecorder] Using legacy rightVirtualCube as virtualCube: {virtualCube.name}");
            }
        }
    }

    #if false
    void OnGUI()
    {
        if (!showDebugGUI) return;

        GUILayout.BeginArea(new Rect(10, 750, 500, 250));
        GUIStyle boxStyle = new GUIStyle(GUI.skin.box);
        GUILayout.BeginVertical(boxStyle);

        GUILayout.Label("<b>=== Experiment Data Recorder ===</b>",
            new GUIStyle(GUI.skin.label) { richText = true, fontSize = 14 });

        GUILayout.Space(5);

        // Participant info
        GUILayout.Label($"<b>Participant:</b> {participantID}",
            new GUIStyle(GUI.skin.label) { richText = true });

        GUILayout.Space(5);

        // Recording status
        if (isRecordingTask1)
        {
            GUI.color = Color.red;
            GUILayout.Label("<b>● RECORDING TASK 1 (No Redirection)</b>",
                new GUIStyle(GUI.skin.label) { richText = true, fontSize = 16 });
            GUI.color = Color.white;
            GUILayout.Label($"Samples: {currentRecording.Count}");
            if (currentRecording.Count > 0)
            {
                GUILayout.Label($"Duration: {(Time.time - currentRecording[0].timestamp):F1}s");
            }
            else
            {
                GUILayout.Label("Duration: 0.0s");
            }
            GUILayout.Label($"Press '{task1Key}' to STOP");
        }
        else if (isRecordingTask2)
        {
            GUI.color = Color.red;
            GUILayout.Label("<b>● RECORDING TASK 2 (With Redirection)</b>",
                new GUIStyle(GUI.skin.label) { richText = true, fontSize = 16 });
            GUI.color = Color.white;
            GUILayout.Label($"Samples: {currentRecording.Count}");
            if (currentRecording.Count > 0)
            {
                GUILayout.Label($"Duration: {(Time.time - currentRecording[0].timestamp):F1}s");
            }
            else
            {
                GUILayout.Label("Duration: 0.0s");
            }
            GUILayout.Label($"Press '{task2Key}' to STOP");
        }
        else
        {
            GUI.color = Color.yellow;
            GUILayout.Label("<b>○ READY</b>",
                new GUIStyle(GUI.skin.label) { richText = true, fontSize = 16 });
            GUI.color = Color.white;
            GUILayout.Label($"Press '{task1Key}' for Task 1 (No Redirection)");
            GUILayout.Label($"Press '{task2Key}' for Task 2 (With Redirection)");
        }

        GUILayout.Space(10);

        // Reference status
        GUILayout.Label("<b>References:</b>", new GUIStyle(GUI.skin.label) { richText = true });
        GUI.color = handTracker != null ? Color.green : Color.red;
        GUILayout.Label($"• Hand Tracker: {(handTracker != null ? handTracker.name : "NOT FOUND")}");
        GUI.color = physicalCube != null ? Color.green : Color.red;
        GUILayout.Label($"• Physical Cube: {(physicalCube != null ? physicalCube.name : "NOT FOUND")}");
        GUI.color = virtualCube != null ? Color.green : Color.red;
        GUILayout.Label($"• Virtual Cube: {(virtualCube != null ? virtualCube.name : "NOT FOUND")}");
        GUI.color = Color.white;

        GUILayout.EndVertical();
        GUILayout.EndArea();
    }
    #endif

    /// <summary>
    /// Public method to change participant ID at runtime
    /// </summary>
    public void SetParticipantID(string id)
    {
        if (isRecordingTask1 || isRecordingTask2)
        {
            Debug.LogWarning("[ExperimentDataRecorder] Cannot change participant ID while recording!");
            return;
        }

        participantID = id;
        if (logEvents)
        {
            Debug.Log($"[ExperimentDataRecorder] Participant ID changed to: {participantID}");
        }
    }
}
