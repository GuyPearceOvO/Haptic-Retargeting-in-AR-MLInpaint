using UnityEngine;
using System.IO;

/// <summary>
/// System B 图像采集脚本
/// 从 PassthroughFrameReceiver 获取网络传输过来的 Inpainted 图像
/// 用于采集 Perfect Image 和 Captured Image，用于 PSNR/SSIM 计算
/// </summary>
public class SystemB_ImageCapture : MonoBehaviour
{
    [Header("图像来源")]
    [SerializeField] private PassthroughFrameReceiver frameReceiver;

    [Header("路径配置")]
    private readonly string gtSavePath = @"C:\Users\39241\Desktop\Experiment\SystemB\Perfect Image";
    private readonly string inpaintedSavePath = @"C:\Users\39241\Desktop\Experiment\SystemB\Captured Image";

    [Header("按键配置")]
    [SerializeField] private KeyCode gtCaptureKey = KeyCode.B;
    [SerializeField] private KeyCode recordToggleKey = KeyCode.R;

    [Header("录制设置")]
    [SerializeField] private float captureInterval = 0.2f;

    private bool isRecording = false;
    private float timeSinceLastCapture = 0f;
    private int frameCounter = 0;
    private bool isInitialized = false;

    private void Start()
    {
        EnsureDirectoriesExist();
        AutoDetectReceiver();
        
        if (frameReceiver != null)
        {
            InitializeComplete();
        }
        else
        {
            Debug.LogWarning("[SystemB_ImageCapture] PassthroughFrameReceiver not found, will retry...");
        }
    }

    private void AutoDetectReceiver()
    {
        if (frameReceiver == null)
        {
            frameReceiver = FindObjectOfType<PassthroughFrameReceiver>();
        }
    }

    private void LateUpdate()
    {
        if (frameReceiver == null)
        {
            AutoDetectReceiver();
        }

        if (frameReceiver != null && !isInitialized)
        {
            InitializeComplete();
        }
    }

    private void InitializeComplete()
    {
        isInitialized = true;
        Debug.Log("[SystemB_ImageCapture] Initialized");
        Debug.Log($"  Perfect Image Path: {gtSavePath}");
        Debug.Log($"  Captured Image Path: {inpaintedSavePath}");
        Debug.Log($"  Press '{gtCaptureKey}' to capture Perfect Image");
        Debug.Log($"  Press '{recordToggleKey}' to start/stop recording");
    }

    private void Update()
    {
        if (!isInitialized || frameReceiver == null)
            return;

        if (Input.GetKeyDown(gtCaptureKey))
        {
            CapturePerfectImage();
        }

        if (Input.GetKeyDown(recordToggleKey))
        {
            ToggleRecording();
        }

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

    private void EnsureDirectoriesExist()
    {
        if (!Directory.Exists(gtSavePath))
        {
            Directory.CreateDirectory(gtSavePath);
            Debug.Log($"[SystemB_ImageCapture] Created folder: {gtSavePath}");
        }

        if (!Directory.Exists(inpaintedSavePath))
        {
            Directory.CreateDirectory(inpaintedSavePath);
            Debug.Log($"[SystemB_ImageCapture] Created folder: {inpaintedSavePath}");
        }
    }

    private void CapturePerfectImage()
    {
        Texture2D texture = frameReceiver.CurrentTexture;
        if (texture == null)
        {
            Debug.LogError("[SystemB_ImageCapture] No texture available from receiver");
            return;
        }

        string fileName = "GT_Background.png";
        string filePath = Path.Combine(gtSavePath, fileName);

        if (SaveTexture(texture, filePath))
        {
            Debug.Log($"[SystemB_ImageCapture] Perfect Image Saved: {filePath}");
        }
    }

    private void CaptureInpaintedFrame()
    {
        Texture2D texture = frameReceiver.CurrentTexture;
        if (texture == null)
        {
            Debug.LogWarning("[SystemB_ImageCapture] No texture available, skipping frame");
            return;
        }

        long timestamp = (long)(Time.realtimeSinceStartup * 1000000);
        string fileName = $"Inpainted_Frame_{timestamp}.png";
        string filePath = Path.Combine(inpaintedSavePath, fileName);

        if (SaveTexture(texture, filePath))
        {
            frameCounter++;
        }
    }

    private bool SaveTexture(Texture2D texture, string filePath)
    {
        try
        {
            byte[] pngData = texture.EncodeToPNG();
            if (pngData == null || pngData.Length == 0)
            {
                Debug.LogError("[SystemB_ImageCapture] Failed to encode texture to PNG");
                return false;
            }

            File.WriteAllBytes(filePath, pngData);
            return true;
        }
        catch (System.Exception ex)
        {
            Debug.LogError($"[SystemB_ImageCapture] Save error: {ex.Message}");
            return false;
        }
    }

    private void ToggleRecording()
    {
        isRecording = !isRecording;
        timeSinceLastCapture = 0f;

        if (isRecording)
        {
            frameCounter = 0;
            Debug.Log("[SystemB_ImageCapture] Recording STARTED");
        }
        else
        {
            Debug.Log($"[SystemB_ImageCapture] Recording STOPPED, captured {frameCounter} frames");
        }
    }

    public bool IsRecording => isRecording;
    public int FrameCount => frameCounter;
}
