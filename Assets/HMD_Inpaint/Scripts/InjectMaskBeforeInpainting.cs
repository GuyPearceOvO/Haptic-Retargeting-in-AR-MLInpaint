using UnityEngine;
using HRTK.MaskedRetargeting;
using System.Reflection;

/// <summary>
/// 在Inpainting执行之前注入mask数据。
/// 通过Hook Image Camera的OnRenderImage事件，在OnRenderCapture之前写入mask。
/// </summary>
public class InjectMaskBeforeInpainting : MonoBehaviour
{
    [Header("Settings")]
    public bool enableInjection = true;
    
    [Header("Transform")]
    [Tooltip("Y轴偏移（像素）")]
    public float yOffset = -160f;
    [Tooltip("X轴偏移（像素）")]
    public float xOffset = 120f;
    
    [Header("Debug")]
    public bool logDebug = true;
    
    private UltraleapMaskRig maskRig;
    private Inpainting inpainting;
    private SourceCamera imageSourceCamera;
    
    private FieldInfo cpuTextureField;
    private FieldInfo leftTexturesField;
    private FieldInfo maskTexField;
    private object leftTextures;
    private RenderTexture maskTexture;
    
    private int logFrame = 0;
    
    private void Start()
    {
        // 明确找左眼的UltraleapMaskRig
        var maskRigs = FindObjectsByType<UltraleapMaskRig>(FindObjectsSortMode.None);
        foreach (var rig in maskRigs)
        {
            if (rig.gameObject.name.Contains("Left"))
            {
                maskRig = rig;
                break;
            }
        }
        
        // 明确找左眼的Inpainting
        var inpaintings = FindObjectsByType<Inpainting>(FindObjectsSortMode.None);
        foreach (var inp in inpaintings)
        {
            if (inp.gameObject.name.Contains("Left"))
            {
                inpainting = inp;
                break;
            }
        }
        
        if (maskRig != null)
        {
            cpuTextureField = typeof(UltraleapMaskRig).GetField("_cpuTexture", 
                BindingFlags.NonPublic | BindingFlags.Instance);
        }
        
        Debug.Log($"[InjectMaskBeforeInpainting] 初始化完成 maskRig={maskRig != null} inpainting={inpainting != null}");
        
        // 延迟设置外部mask源，确保UltraleapMaskRig已初始化
        Invoke(nameof(SetupExternalMask), 0.5f);
    }
    
    private void SetupExternalMask()
    {
        if (!enableInjection) return;
        if (maskRig == null || inpainting == null) return;
        if (cpuTextureField == null) return;
        
        var srcTex = cpuTextureField.GetValue(maskRig) as Texture2D;
        if (srcTex != null)
        {
            // 直接用反射设置，避免SetExternalMaskTexture的内部逻辑干扰
            var externalMaskField = typeof(HRTK.MaskedRetargeting.Inpainting).GetField("externalMaskTexture", 
                BindingFlags.NonPublic | BindingFlags.Instance);
            var maskOffsetField = typeof(HRTK.MaskedRetargeting.Inpainting).GetField("maskOffset", 
                BindingFlags.NonPublic | BindingFlags.Instance);
            
            if (externalMaskField != null)
            {
                externalMaskField.SetValue(inpainting, srcTex);
            }
            if (maskOffsetField != null)
            {
                maskOffsetField.SetValue(inpainting, new Vector2(xOffset, yOffset));
            }
            
            Debug.Log($"[InjectMaskBeforeInpainting] 已设置外部mask源: {srcTex.name} ({srcTex.width}x{srcTex.height}) offset=({xOffset},{yOffset})");
        }
    }
    
    private void Update()
    {
        // 每帧更新外部mask源（因为_cpuTexture内容会变化）
        if (!enableInjection) return;
        if (maskRig == null || inpainting == null) 
        {
            if (Time.frameCount % 120 == 0)
            {
                Debug.LogWarning($"[InjectMaskBeforeInpainting.Update] maskRig={maskRig != null} inpainting={inpainting != null}");
            }
            return;
        }
        if (cpuTextureField == null) return;
        
        var srcTex = cpuTextureField.GetValue(maskRig) as Texture2D;
        if (srcTex != null)
        {
            // 直接用反射设置，避免SetExternalMaskTexture的内部逻辑干扰
            var externalMaskField = typeof(HRTK.MaskedRetargeting.Inpainting).GetField("externalMaskTexture", 
                BindingFlags.NonPublic | BindingFlags.Instance);
            var maskOffsetField = typeof(HRTK.MaskedRetargeting.Inpainting).GetField("maskOffset", 
                BindingFlags.NonPublic | BindingFlags.Instance);
            
            if (externalMaskField != null)
            {
                externalMaskField.SetValue(inpainting, srcTex);
            }
            if (maskOffsetField != null)
            {
                maskOffsetField.SetValue(inpainting, new Vector2(xOffset, yOffset));
            }
            
            if (Time.frameCount % 120 == 0)
            {
                Debug.Log($"[InjectMaskBeforeInpainting.Update] 已设置左眼外部mask: {srcTex.name}");
            }
        }
    }
}
