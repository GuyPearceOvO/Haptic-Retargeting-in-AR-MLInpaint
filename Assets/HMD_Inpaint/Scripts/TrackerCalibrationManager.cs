using UnityEngine;

/// <summary>
/// 统一管理物理方块和虚拟手的位置偏移校准
/// 在 Inspector 中手动调整偏移值，自动应用到对应的组件
/// </summary>
public class TrackerCalibrationManager : MonoBehaviour
{
    [Header("Global Offset (Apply to Both)")]
    [Tooltip("全局 X 轴偏移（同时应用到方块和手部）")]
    [Range(-0.5f, 0.5f)]
    public float globalOffsetX = 0f;

    [Tooltip("全局 Y 轴偏移（同时应用到方块和手部）")]
    [Range(-0.5f, 0.5f)]
    public float globalOffsetY = 0f;

    [Tooltip("全局 Z 轴偏移（同时应用到方块和手部）")]
    [Range(-2f, 2f)]
    public float globalOffsetZ = 0f;

    [Header("Global Rotation (Apply to Both)")]
    [Tooltip("全局 X 轴旋转（同时应用到方块和手部）")]
    [Range(-180f, 180f)]
    public float globalRotationX = 0f;

    [Tooltip("全局 Y 轴旋转（同时应用到方块和手部）")]
    [Range(-180f, 180f)]
    public float globalRotationY = 0f;

    [Tooltip("全局 Z 轴旋转（同时应用到方块和手部）")]
    [Range(-180f, 180f)]
    public float globalRotationZ = 0f;

    [Header("Physical Cube (ViveTrackerObject)")]
    [Tooltip("物理方块对象（带 ViveTrackerObject 组件）")]
    public ViveTrackerObject physicalCubeTracker;

    [Header("Physical Cube Position Offset")]
    [Tooltip("物理方块 X 轴偏移（左右）")]
    [Range(-0.5f, 0.5f)]
    public float physicalCubeOffsetX = 0f;

    [Tooltip("物理方块 Y 轴偏移（上下）")]
    [Range(-0.5f, 0.5f)]
    public float physicalCubeOffsetY = 0f;

    [Tooltip("物理方块 Z 轴偏移（前后）")]
    [Range(-2f, 2f)]
    public float physicalCubeOffsetZ = 0f;

    [Header("Virtual Hand (MovementController)")]
    [Tooltip("虚拟手对象（带 MovementController 组件）")]
    public MovementController virtualHandController;

    [Header("Virtual Hand Position Offset")]
    [Tooltip("虚拟手 X 轴偏移（左右）")]
    [Range(-0.5f, 0.5f)]
    public float virtualHandOffsetX = 0f;

    [Tooltip("虚拟手 Y 轴偏移（上下）")]
    [Range(-0.5f, 0.5f)]
    public float virtualHandOffsetY = 0f;

    [Tooltip("虚拟手 Z 轴偏移（前后）")]
    [Range(-2f, 2f)]
    public float virtualHandOffsetZ = 0f;

    [Header("Virtual Hand Speed")]
    [Tooltip("虚拟手跟踪速度缩放（1.0 = 正常，>1.0 = 更快，<1.0 = 更慢）")]
    [Range(0.1f, 2.0f)]
    public float virtualHandSpeedMultiplier = 1.0f;

    [Header("Output Quad Position Offset")]
    [Tooltip("左眼 Output Quad 的位置偏移（用于微调 Inpainting 背景位置）")]
    public Vector3 leftQuadPositionOffset = Vector3.zero;

    [Tooltip("右眼 Output Quad 的位置偏移（用于微调 Inpainting 背景位置）")]
    public Vector3 rightQuadPositionOffset = Vector3.zero;

    [Header("Debug Info")]
    [Tooltip("显示当前位置信息")]
    public bool showDebugInfo = true;

    private void Start()
    {
        // 从组件中读取当前的偏移值（如果已经设置过）
        if (physicalCubeTracker != null)
        {
            Vector3 offset = physicalCubeTracker.positionOffset;
            physicalCubeOffsetX = offset.x;
            physicalCubeOffsetY = offset.y;
            physicalCubeOffsetZ = offset.z;
        }

        if (virtualHandController != null)
        {
            Vector3 offset = virtualHandController.viveTrackerPositionOffset;
            virtualHandOffsetX = offset.x;
            virtualHandOffsetY = offset.y;
            virtualHandOffsetZ = offset.z;
        }

        Debug.Log("[TrackerCalibrationManager] Initialized");
        Debug.Log($"  Physical Cube Offset: ({physicalCubeOffsetX:F6}, {physicalCubeOffsetY:F6}, {physicalCubeOffsetZ:F6})");
        Debug.Log($"  Virtual Hand Offset: ({virtualHandOffsetX:F6}, {virtualHandOffsetY:F6}, {virtualHandOffsetZ:F6})");
    }

    private void Update()
    {
        // 实时将 Inspector 中的偏移值应用到各个组件
        ApplyOffsets();
    }

    /// <summary>
    /// 将偏移值应用到各个组件
    /// </summary>
    private void ApplyOffsets()
    {
        // 应用物理方块偏移（全局偏移 + 单独偏移）
        if (physicalCubeTracker != null)
        {
            physicalCubeTracker.positionOffset = new Vector3(
                globalOffsetX + physicalCubeOffsetX,
                globalOffsetY + physicalCubeOffsetY,
                globalOffsetZ + physicalCubeOffsetZ
            );
            physicalCubeTracker.rotationOffset = new Vector3(
                globalRotationX,
                globalRotationY,
                globalRotationZ
            );
        }

        // 应用虚拟手偏移（全局偏移 + 单独偏移）
        if (virtualHandController != null)
        {
            virtualHandController.viveTrackerPositionOffset = new Vector3(
                globalOffsetX + virtualHandOffsetX,
                globalOffsetY + virtualHandOffsetY,
                globalOffsetZ + virtualHandOffsetZ
            );
            virtualHandController.viveTrackerRotationOffset = new Vector3(
                globalRotationX,
                globalRotationY,
                globalRotationZ
            );
            virtualHandController.viveTrackerSpeedMultiplier = virtualHandSpeedMultiplier;
        }
    }

    /// <summary>
    /// 打印当前所有偏移值到 Console
    /// </summary>
    [ContextMenu("Print All Offsets")]
    public void PrintAllOffsets()
    {
        Debug.Log("============================================================");
        Debug.Log("[TrackerCalibrationManager] CURRENT OFFSETS:");
        Debug.Log("");
        Debug.Log("Global Offset (Applied to Both):");
        Debug.Log($"  Position Offset: ({globalOffsetX:F6}, {globalOffsetY:F6}, {globalOffsetZ:F6})");
        Debug.Log($"  Rotation Offset: ({globalRotationX:F2}, {globalRotationY:F2}, {globalRotationZ:F2})");
        Debug.Log("");
        Debug.Log("Physical Cube (Individual):");
        Debug.Log($"  Position Offset: ({physicalCubeOffsetX:F6}, {physicalCubeOffsetY:F6}, {physicalCubeOffsetZ:F6})");
        Debug.Log($"  Total Position: ({(globalOffsetX + physicalCubeOffsetX):F6}, {(globalOffsetY + physicalCubeOffsetY):F6}, {(globalOffsetZ + physicalCubeOffsetZ):F6})");
        Debug.Log($"  Total Rotation: ({globalRotationX:F2}, {globalRotationY:F2}, {globalRotationZ:F2})");
        Debug.Log("");
        Debug.Log("Virtual Hand (Individual):");
        Debug.Log($"  Position Offset: ({virtualHandOffsetX:F6}, {virtualHandOffsetY:F6}, {virtualHandOffsetZ:F6})");
        Debug.Log($"  Total Position: ({(globalOffsetX + virtualHandOffsetX):F6}, {(globalOffsetY + virtualHandOffsetY):F6}, {(globalOffsetZ + virtualHandOffsetZ):F6})");
        Debug.Log($"  Total Rotation: ({globalRotationX:F2}, {globalRotationY:F2}, {globalRotationZ:F2})");
        Debug.Log("============================================================");
    }

    /// <summary>
    /// 重置所有偏移为零
    /// </summary>
    [ContextMenu("Reset All Offsets")]
    public void ResetAllOffsets()
    {
        globalOffsetX = 0f;
        globalOffsetY = 0f;
        globalOffsetZ = 0f;
        globalRotationX = 0f;
        globalRotationY = 0f;
        globalRotationZ = 0f;
        physicalCubeOffsetX = 0f;
        physicalCubeOffsetY = 0f;
        physicalCubeOffsetZ = 0f;
        virtualHandOffsetX = 0f;
        virtualHandOffsetY = 0f;
        virtualHandOffsetZ = 0f;

        Debug.Log("[TrackerCalibrationManager] All offsets reset to zero");
    }

    /// <summary>
    /// 只重置全局偏移
    /// </summary>
    [ContextMenu("Reset Global Offset Only")]
    public void ResetGlobalOffset()
    {
        globalOffsetX = 0f;
        globalOffsetY = 0f;
        globalOffsetZ = 0f;
        globalRotationX = 0f;
        globalRotationY = 0f;
        globalRotationZ = 0f;

        Debug.Log("[TrackerCalibrationManager] Global offset reset to zero");
    }

    /// <summary>
    /// 只重置单独偏移
    /// </summary>
    [ContextMenu("Reset Individual Offsets Only")]
    public void ResetIndividualOffsets()
    {
        physicalCubeOffsetX = 0f;
        physicalCubeOffsetY = 0f;
        physicalCubeOffsetZ = 0f;
        virtualHandOffsetX = 0f;
        virtualHandOffsetY = 0f;
        virtualHandOffsetZ = 0f;

        Debug.Log("[TrackerCalibrationManager] Individual offsets reset to zero");
    }

    /// <summary>
    /// 从组件中同步当前的偏移值到 Inspector
    /// </summary>
    [ContextMenu("Sync From Components")]
    public void SyncFromComponents()
    {
        if (physicalCubeTracker != null)
        {
            Vector3 offset = physicalCubeTracker.positionOffset;
            physicalCubeOffsetX = offset.x;
            physicalCubeOffsetY = offset.y;
            physicalCubeOffsetZ = offset.z;
        }

        if (virtualHandController != null)
        {
            Vector3 offset = virtualHandController.viveTrackerPositionOffset;
            virtualHandOffsetX = offset.x;
            virtualHandOffsetY = offset.y;
            virtualHandOffsetZ = offset.z;
        }

        Debug.Log("[TrackerCalibrationManager] Synced offsets from components");
    }

    private void OnValidate()
    {
        // 在 Inspector 中修改值时，实时应用到组件
        if (Application.isPlaying)
        {
            ApplyOffsets();
        }
    }

#if UNITY_EDITOR
    private void OnDrawGizmos()
    {
        if (!showDebugInfo) return;

        // 显示物理方块的位置和偏移
        if (physicalCubeTracker != null)
        {
            Vector3 cubePos = physicalCubeTracker.transform.position;
            Gizmos.color = Color.green;
            Gizmos.DrawWireSphere(cubePos, 0.05f);

            // 显示偏移向量
            Vector3 offset = new Vector3(physicalCubeOffsetX, physicalCubeOffsetY, physicalCubeOffsetZ);
            if (offset.magnitude > 0.001f)
            {
                Gizmos.color = Color.yellow;
                Gizmos.DrawLine(cubePos - offset, cubePos);
            }
        }

        // 显示虚拟手的位置和偏移
        if (virtualHandController != null)
        {
            Vector3 handPos = virtualHandController.transform.position;
            Gizmos.color = Color.cyan;
            Gizmos.DrawWireSphere(handPos, 0.03f);

            // 显示偏移向量
            Vector3 offset = new Vector3(virtualHandOffsetX, virtualHandOffsetY, virtualHandOffsetZ);
            if (offset.magnitude > 0.001f)
            {
                Gizmos.color = Color.magenta;
                Gizmos.DrawLine(handPos - offset, handPos);
            }
        }
    }
#endif
}
