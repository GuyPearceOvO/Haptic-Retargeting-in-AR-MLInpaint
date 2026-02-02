using UnityEngine;
using System.IO;
using System;
using System.Reflection;
using HRTK.MaskedRetargeting;

/// <summary>
/// System A 图像采集脚本
/// 用于采集 Ground Truth 和 Inpainted 图像序列，用于 PSNR 计算
/// </summary>
public class SystemA_ImageCapture : MonoBehaviour
{
    [Header("目标 RenderTexture")]
    [SerializeField] private RenderTexture targetTexture;

    [Header("路径配置")]
    private readonly string gtSavePath = @"C:\Users\39241\Desktop\Experiment\SystemA\Perfect Image";
    private readonly string inpaintedSavePath = @"C:\Users\39241\Desktop\Experiment\SystemA\Captured Image";

    [Header("按键配置")]
    [SerializeField] private KeyCode gtCaptureKey = KeyCode.B;
    [SerializeField] private KeyCode recordToggleKey = KeyCode.R;

    [Header("录制设置")]
    [SerializeField] private float captureInterval = 0.2f; // 每0.2秒保存一张

    // 内部状态
    private bool isRecording = false;
    private float timeSinceLastCapture = 0f;
    private int frameCounter = 0;
    private bool isInitialized = false;

    private void Start()
    {
        // 创建必要的文件夹
        EnsureDirectoriesExist();

        // 如果 RenderTexture 未设置，尝试自动获取
        if (targetTexture == null)
        {
            if (!TryAutoSetupRenderTexture())
            {
                Debug.LogWarning("[SystemA_ImageCapture] 无法自动获取 RenderTexture，将在 LateUpdate 中重试");
                return;
            }
        }

        InitializeComplete();
    }

    private void LateUpdate()
    {
        // 如果还未初始化，继续尝试
        if (targetTexture == null && !TryAutoSetupRenderTexture())
        {
            return;
        }

        // 如果刚刚初始化成功，输出日志
        if (targetTexture != null && !isInitialized)
        {
            InitializeComplete();
        }
    }

    private bool TryAutoSetupRenderTexture()
    {
        try
        {
            var cameraRig = GameObject.Find("[BuildingBlock] Camera Rig");
            if (cameraRig == null) return false;

            var leftEye = cameraRig.transform.Find("TrackingSpace/LeftEyeAnchor");
            if (leftEye == null) return false;

            var inpainting = leftEye.Find("Inpainting (Left)")?.GetComponent<Inpainting>();
            if (inpainting == null) return false;

            // 尝试获取 leftTextures 中的 outputTexture
            var leftTexturesField = typeof(Inpainting).GetField("leftTextures", 
                BindingFlags.NonPublic | BindingFlags.Instance);
            
            if (leftTexturesField == null) return false;

            var leftTextures = leftTexturesField.GetValue(inpainting);
            if (leftTextures == null) return false;

            var outputTexField = leftTextures.GetType().GetField("outputTexture");
            if (outputTexField == null) return false;

            var outputTexture = outputTexField.GetValue(leftTextures) as RenderTexture;
            if (outputTexture == null) return false;

            targetTexture = outputTexture;
            return true;
        }
        catch
        {
            return false;
        }
    }

    private void InitializeComplete()
    {
        isInitialized = true;
        Debug.Log("[SystemA_ImageCapture] 初始化完成");
        Debug.Log($"  RenderTexture: {targetTexture.name} ({targetTexture.width}x{targetTexture.height})");
        Debug.Log($"  GT 保存路径: {gtSavePath}");
        Debug.Log($"  Inpainted 保存路径: {inpaintedSavePath}");
        Debug.Log($"  按 '{gtCaptureKey}' 保存 Ground Truth");
        Debug.Log($"  按 '{recordToggleKey}' 开始/停止录制");
    }

    private void Update()
    {
        // 如果还未初始化，跳过
        if (targetTexture == null || !isInitialized)
            return;

        // 检查 GT 采集按键
        if (Input.GetKeyDown(gtCaptureKey))
        {
            CaptureGroundTruth();
        }

        // 检查录制切换按键
        if (Input.GetKeyDown(recordToggleKey))
        {
            ToggleRecording();
        }

        // 如果正在录制，处理定时采集
        if (isRecording)
        {
            timeSinceLastCapture += Time.unscaledDeltaTime;

            if (timeSinceLastCapture >= captureInterval)
            {
                CaptureInpaintedFrame();
                timeSinceLastCapture = 0f;
            }
        }
    }

    /// <summary>
    /// 确保所有必要的文件夹存在
    /// </summary>
    private void EnsureDirectoriesExist()
    {
        if (!Directory.Exists(gtSavePath))
        {
            Directory.CreateDirectory(gtSavePath);
            Debug.Log($"[SystemA_ImageCapture] 创建 GT 保存文件夹: {gtSavePath}");
        }

        if (!Directory.Exists(inpaintedSavePath))
        {
            Directory.CreateDirectory(inpaintedSavePath);
            Debug.Log($"[SystemA_ImageCapture] 创建 Inpainted 保存文件夹: {inpaintedSavePath}");
        }
    }

    /// <summary>
    /// 采集 Ground Truth 图像
    /// </summary>
    private void CaptureGroundTruth()
    {
        if (targetTexture == null)
        {
            Debug.LogError("[SystemA_ImageCapture] targetTexture 为空，无法采集");
            return;
        }

        string fileName = "GT_Background.png";
        string filePath = Path.Combine(gtSavePath, fileName);

        if (CaptureRenderTexture(targetTexture, filePath))
        {
            Debug.Log($"[SystemA_ImageCapture] Ground Truth Saved: {filePath}");
        }
        else
        {
            Debug.LogError($"[SystemA_ImageCapture] 保存 Ground Truth 失败");
        }
    }

    /// <summary>
    /// 采集 Inpainted 帧
    /// </summary>
    private void CaptureInpaintedFrame()
    {
        if (targetTexture == null)
        {
            Debug.LogError("[SystemA_ImageCapture] targetTexture 为空，无法采集");
            return;
        }

        // 生成时间戳作为文件名
        long timestamp = (long)(Time.realtimeSinceStartup * 1000000); // 微秒级时间戳
        string fileName = $"Inpainted_Frame_{timestamp}.png";
        string filePath = Path.Combine(inpaintedSavePath, fileName);

        if (CaptureRenderTexture(targetTexture, filePath))
        {
            frameCounter++;
            // Debug.Log($"[SystemA_ImageCapture] 已采集第 {frameCounter} 帧: {fileName}");
        }
        else
        {
            Debug.LogError($"[SystemA_ImageCapture] 保存 Inpainted 帧失败");
        }
    }

    /// <summary>
    /// 从 RenderTexture 采集图像并保存为 PNG
    /// </summary>
    /// <param name="renderTexture">源 RenderTexture</param>
    /// <param name="filePath">保存文件路径</param>
    /// <returns>是否成功保存</returns>
    private bool CaptureRenderTexture(RenderTexture renderTexture, string filePath)
    {
        try
        {
            // 保存当前的 RenderTexture.active
            RenderTexture previousActive = RenderTexture.active;

            // 设置目标 RenderTexture 为活跃
            RenderTexture.active = renderTexture;

            // 创建 Texture2D 用于读取像素
            Texture2D texture = new Texture2D(renderTexture.width, renderTexture.height, TextureFormat.RGB24, false);

            // 读取 RenderTexture 的像素数据
            texture.ReadPixels(new Rect(0, 0, renderTexture.width, renderTexture.height), 0, 0);
            texture.Apply();

            // 编码为 PNG
            byte[] pngData = texture.EncodeToPNG();

            // 销毁临时 Texture2D，防止内存泄漏
            Destroy(texture);

            // 恢复之前的 RenderTexture.active
            RenderTexture.active = previousActive;

            // 写入文件
            File.WriteAllBytes(filePath, pngData);

            return true;
        }
        catch (System.Exception ex)
        {
            Debug.LogError($"[SystemA_ImageCapture] 采集图像时出错: {ex.Message}");
            
            // 确保恢复 RenderTexture.active
            RenderTexture.active = null;
            
            return false;
        }
    }

    /// <summary>
    /// 切换录制状态
    /// </summary>
    private void ToggleRecording()
    {
        isRecording = !isRecording;
        timeSinceLastCapture = 0f;
        frameCounter = 0;

        if (isRecording)
        {
            Debug.Log("[SystemA_ImageCapture] ▶ 开始录制 Inpainted 序列");
        }
        else
        {
            Debug.Log($"[SystemA_ImageCapture] ⏹ 停止录制，共采集 {frameCounter} 帧");
        }
    }

    /// <summary>
    /// 获取当前录制状态
    /// </summary>
    public bool IsRecording => isRecording;

    /// <summary>
    /// 获取已采集的帧数
    /// </summary>
    public int GetFrameCount => frameCounter;
}
