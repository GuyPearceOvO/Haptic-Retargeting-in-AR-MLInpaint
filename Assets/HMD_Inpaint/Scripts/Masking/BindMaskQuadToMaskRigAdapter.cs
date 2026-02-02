using UnityEngine;

/// <summary>
/// Binds a MaskRigAdapter's generated RenderTexture to a quad material so that
/// a regular camera (e.g., the Inpainting mask camera) can render the mask by
/// simply drawing this quad on the "Mask" layer.
/// - Attach this to the same GameObject that has the MeshRenderer for the "Mask Quad".
/// - Assign the corresponding MaskRigAdapter (left/right).
/// - Ensure the material uses a shader that interprets the texture alpha as mask,
///   e.g. Samples/Masked Retargeting/Shaders/MaskPassthrough.shader.
/// </summary>
[DisallowMultipleComponent]
public sealed class BindMaskQuadToMaskRigAdapter : MonoBehaviour
{
    [Header("Source")]
    [SerializeField] private MaskRigAdapter m_maskRigAdapter;

    [Header("Target")]
    [SerializeField] private Renderer m_targetRenderer;
    [SerializeField] private string m_textureProperty = "_MainTex";
    [SerializeField] private bool m_assignEveryFrame;

    private void Reset()
    {
        m_targetRenderer = GetComponent<Renderer>();
        if (m_maskRigAdapter == null)
        {
            m_maskRigAdapter = GetComponentInParent<MaskRigAdapter>();
        }
    }

    private void Awake()
    {
        if (m_targetRenderer == null) m_targetRenderer = GetComponent<Renderer>();
        TryAssign();
    }

    private void LateUpdate()
    {
        if (m_assignEveryFrame)
        {
            TryAssign();
        }
    }

    private void TryAssign()
    {
        if (m_targetRenderer == null || m_maskRigAdapter == null) return;
        var rt = m_maskRigAdapter.CurrentMaskTexture;
        if (rt == null) return;

        var mat = m_targetRenderer.material; // instance so we don't affect shared material across both eyes
        if (mat != null)
        {
            if (mat.HasProperty(m_textureProperty))
            {
                mat.SetTexture(m_textureProperty, rt);
            }
        }
    }
}

