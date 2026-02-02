using UnityEngine;
using HRTK.MaskedRetargeting;
using System.Reflection;

/// <summary>
/// 辅助脚本：自动为 SystemA_ImageCapture 设置 RenderTexture
/// </summary>
public class SetupImageCapture : MonoBehaviour
{
    private void Start()
    {
        // 查找 Inpainting 组件
        var cameraRig = GameObject.Find("[BuildingBlock] Camera Rig");
        if (cameraRig == null)
        {
            Debug.LogError("[SetupImageCapture] 找不到 Camera Rig");
            return;
        }

        var leftEye = cameraRig.transform.Find("TrackingSpace/LeftEyeAnchor");
        if (leftEye == null)
        {
            Debug.LogError("[SetupImageCapture] 找不到 LeftEyeAnchor");
            return;
        }

        var inpainting = leftEye.Find("Inpainting (Left)")?.GetComponent<Inpainting>();
        if (inpainting == null)
        {
            Debug.LogError("[SetupImageCapture] 找不到 Inpainting 组件");
            return;
        }

        // 尝试获取 leftTextures 中的 outputTexture
        var leftTexturesField = typeof(Inpainting).GetField("leftTextures", 
            BindingFlags.NonPublic | BindingFlags.Instance);
        
        if (leftTexturesField != null)
        {
            var leftTextures = leftTexturesField.GetValue(inpainting);
            if (leftTextures != null)
            {
                var outputTexField = leftTextures.GetType().GetField("outputTexture");
                if (outputTexField != null)
                {
                    var outputTexture = outputTexField.GetValue(leftTextures) as RenderTexture;
                    if (outputTexture != null)
                    {
                        var imageCapture = GetComponent<SystemA_ImageCapture>();
                        if (imageCapture != null)
                        {
                            var targetTextureField = typeof(SystemA_ImageCapture).GetField("targetTexture", 
                                BindingFlags.NonPublic | BindingFlags.Instance);
                            
                            if (targetTextureField != null)
                            {
                                targetTextureField.SetValue(imageCapture, outputTexture);
                                Debug.Log($"[SetupImageCapture] 已设置 RenderTexture: {outputTexture.name} ({outputTexture.width}x{outputTexture.height})");
                                Destroy(this);
                                return;
                            }
                        }
                    }
                }
            }
        }

        Debug.LogWarning("[SetupImageCapture] 自动设置失败，将在 LateUpdate 中重试");
        // 延迟重试
        Invoke(nameof(DelayedSetup), 0.5f);
    }

    /// <summary>
    /// 延迟设置（当 Inpainting 还未初始化时调用）
    /// </summary>
    private void DelayedSetup()
    {
        var cameraRig = GameObject.Find("[BuildingBlock] Camera Rig");
        if (cameraRig == null)
        {
            Debug.LogError("[SetupImageCapture] 延迟设置失败：找不到 Camera Rig");
            Destroy(this);
            return;
        }

        var leftEye = cameraRig.transform.Find("TrackingSpace/LeftEyeAnchor");
        if (leftEye == null)
        {
            Debug.LogError("[SetupImageCapture] 延迟设置失败：找不到 LeftEyeAnchor");
            Destroy(this);
            return;
        }

        var inpainting = leftEye.Find("Inpainting (Left)")?.GetComponent<Inpainting>();
        if (inpainting == null)
        {
            Debug.LogError("[SetupImageCapture] 延迟设置失败：找不到 Inpainting 组件");
            Destroy(this);
            return;
        }

        // 尝试获取 leftTextures 中的 outputTexture
        var leftTexturesField = typeof(Inpainting).GetField("leftTextures", 
            BindingFlags.NonPublic | BindingFlags.Instance);
        
        if (leftTexturesField != null)
        {
            var leftTextures = leftTexturesField.GetValue(inpainting);
            if (leftTextures != null)
            {
                var outputTexField = leftTextures.GetType().GetField("outputTexture");
                if (outputTexField != null)
                {
                    var outputTexture = outputTexField.GetValue(leftTextures) as RenderTexture;
                    if (outputTexture != null)
                    {
                        var imageCapture = GetComponent<SystemA_ImageCapture>();
                        if (imageCapture != null)
                        {
                            var targetTextureField = typeof(SystemA_ImageCapture).GetField("targetTexture", 
                                BindingFlags.NonPublic | BindingFlags.Instance);
                            
                            if (targetTextureField != null)
                            {
                                targetTextureField.SetValue(imageCapture, outputTexture);
                                Debug.Log($"[SetupImageCapture] 延迟设置成功：{outputTexture.name} ({outputTexture.width}x{outputTexture.height})");
                                Destroy(this);
                                return;
                            }
                        }
                    }
                }
            }
        }

        Debug.LogError("[SetupImageCapture] 延迟设置失败，请手动在 Inspector 中设置 RenderTexture");
        Destroy(this);
    }
}
