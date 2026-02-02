using UnityEngine;

/// <summary>
/// Synchronizes the position of a virtual cube to be parallel to a physical cube.
/// Used for Haptic Retargeting experiments where two virtual cubes correspond to one physical cube.
/// </summary>
public class ParallelCubeSync : MonoBehaviour
{
    [Header("Reference")]
    [Tooltip("The physical cube (tracked by VIVE Tracker)")]
    public Transform physicalCubeLeft;

    [Header("Offset")]
    [Tooltip("Horizontal offset from the physical cube (X axis)")]
    public float horizontalOffset = 0.3f;

    [Tooltip("Keep Y and Z the same as physical cube")]
    public bool syncYZ = true;

    [Header("Rotation Sync")]
    [Tooltip("Synchronize rotation with physical cube")]
    public bool syncRotation = true;

    [Header("Debug")]
    public bool showDebugGUI = false;

    private void Update()
    {
        if (physicalCubeLeft == null)
        {
            return;
        }

        Vector3 targetPosition = transform.position;

        if (syncYZ)
        {
            // Keep Y and Z the same as physical cube, only change X
            targetPosition.x = physicalCubeLeft.position.x + horizontalOffset;
            targetPosition.y = physicalCubeLeft.position.y;
            targetPosition.z = physicalCubeLeft.position.z;
        }
        else
        {
            // Only offset X
            targetPosition.x = physicalCubeLeft.position.x + horizontalOffset;
        }

        transform.position = targetPosition;

        // Synchronize rotation
        if (syncRotation)
        {
            transform.rotation = physicalCubeLeft.rotation;
        }
    }

    private void OnGUI()
    {
        if (!showDebugGUI)
        {
            return;
        }

        GUILayout.BeginArea(new Rect(10, 500, 400, 150));
        GUIStyle boxStyle = new GUIStyle(GUI.skin.box);
        GUILayout.BeginVertical(boxStyle);

        GUILayout.Label("<b>=== ParallelCubeSync ===</b>",
            new GUIStyle(GUI.skin.label) { richText = true });

        if (physicalCubeLeft != null)
        {
            GUILayout.Label($"Physical Cube (Left): {physicalCubeLeft.position:F3}");
            GUILayout.Label($"Virtual Cube (Right): {transform.position:F3}");
            GUILayout.Label($"Horizontal Offset: {horizontalOffset:F3}");

            GUILayout.Space(5);

            GUILayout.BeginHorizontal();
            GUILayout.Label("Offset:", GUILayout.Width(50));
            if (GUILayout.Button("-0.1")) horizontalOffset -= 0.1f;
            if (GUILayout.Button("-0.01")) horizontalOffset -= 0.01f;
            GUILayout.Label($"{horizontalOffset:F2}", GUILayout.Width(50));
            if (GUILayout.Button("+0.01")) horizontalOffset += 0.01f;
            if (GUILayout.Button("+0.1")) horizontalOffset += 0.1f;
            GUILayout.EndHorizontal();
        }
        else
        {
            GUILayout.Label("<color=red>Physical Cube Left not assigned!</color>",
                new GUIStyle(GUI.skin.label) { richText = true });
        }

        GUILayout.EndVertical();
        GUILayout.EndArea();
    }
}
