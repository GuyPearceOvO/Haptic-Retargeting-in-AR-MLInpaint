using UnityEngine;
using HRTK.MaskedRetargeting;
using System.Reflection;

/// <summary>
/// 为右眼Inpainting注入mask数据
/// 参考InjectMaskBeforeInpainting，但专门处理右眼
/// </summary>
public class InjectMaskBeforeInpaintingRight : MonoBehaviour
{
    [Header("Settings")]
    public bool enableInjection = true;
    
    [Header("Transform")]
    [Tooltip("Y轴偏移（像素）")]
    public float yOffset = 120f;
    [Tooltip("X轴偏移（像素）")]
    public float xOffset = 170f;
    
    [Header("Debug")]
    public bool logDebug = true;
    
    private UltraleapMaskRig maskRig;
    private Inpainting inpainting;
    
    private FieldInfo cpuTextureField;
    
    private void Start()
    {
        // 明确找右眼的UltraleapMaskRig
        var maskRigs = FindObjectsByType<UltraleapMaskRig>(FindObjectsSortMode.None);
        foreach (var rig in maskRigs)
        {
            if (rig.gameObject.name.Contains("Right"))
            {
                maskRig = rig;
                break;
            }
        }
        
        // 明确找右眼的Inpainting
        var inpaintings = FindObjectsByType<Inpainting>(FindObjectsSortMode.None);
        foreach (var inp in inpaintings)
        {
            if (inp.gameObject.name.Contains("Right"))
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
        
        Debug.Log($"[InjectMaskBeforeInpaintingRight] 初始化完成 maskRig={maskRig != null} inpainting={inpainting != null}");
        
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
            var externalMaskField = typeof(Inpainting).GetField("externalMaskTexture", 
                BindingFlags.NonPublic | BindingFlags.Instance);
            var maskOffsetField = typeof(Inpainting).GetField("maskOffset", 
                BindingFlags.NonPublic | BindingFlags.Instance);
            
            if (externalMaskField != null)
            {
                externalMaskField.SetValue(inpainting, srcTex);
            }
            if (maskOffsetField != null)
            {
                maskOffsetField.SetValue(inpainting, new Vector2(xOffset, yOffset));
            }
            
            Debug.Log($"[InjectMaskBeforeInpaintingRight] 已设置外部mask源: {srcTex.name} ({srcTex.width}x{srcTex.height}) offset=({xOffset},{yOffset})");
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
                Debug.LogWarning($"[InjectMaskBeforeInpaintingRight.Update] maskRig={maskRig != null} inpainting={inpainting != null}");
            }
            return;
        }
        if (cpuTextureField == null) return;
        
        var srcTex = cpuTextureField.GetValue(maskRig) as Texture2D;
        if (srcTex != null)
        {
            // 直接用反射设置，避免SetExternalMaskTexture的内部逻辑干扰
            var externalMaskField = typeof(Inpainting).GetField("externalMaskTexture", 
                BindingFlags.NonPublic | BindingFlags.Instance);
            var maskOffsetField = typeof(Inpainting).GetField("maskOffset", 
                BindingFlags.NonPublic | BindingFlags.Instance);
            
            if (externalMaskField != null)
            {
                externalMaskField.SetValue(inpainting, srcTex);
            }
            if (maskOffsetField != null)
            {
                maskOffsetField.SetValue(inpainting, new Vector2(xOffset, yOffset));
            }
            
            if (Time.frameCount % 120 == 0 && logDebug)
            {
                Debug.Log($"[InjectMaskBeforeInpaintingRight.Update] 已设置右眼外部mask: {srcTex.name}");
            }
        }
    }
}
