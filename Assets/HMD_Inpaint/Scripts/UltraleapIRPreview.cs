using Leap;
using UnityEngine;

/// <summary>
/// Displays the Ultraleap IR combined texture on a Renderer so we can quickly
/// verify that images arrive inside the Unity editor without any other systems.
/// </summary>
[DisallowMultipleComponent]
[RequireComponent(typeof(MeshRenderer))]
[RequireComponent(typeof(MeshFilter))]
public class UltraleapIRPreview : MonoBehaviour
{
    private static readonly int MainTexId = Shader.PropertyToID("_MainTex");

    public enum EyeSelection
    {
        Combined = 0,
        Left = 1,
        Right = 2
    }

    [SerializeField] private LeapImageRetriever imageRetriever;
    [SerializeField] private Renderer targetRenderer;
    [SerializeField] private EyeSelection eyeToDisplay = EyeSelection.Left;
    [SerializeField] private bool invertV = true;
    [SerializeField] private bool swapEyes = false;
    [SerializeField] [Tooltip("Optional camera to face. Falls back to Camera.main if left empty.")]
    private Transform lookAtCamera;
    [SerializeField] [Tooltip("Keep the quad in front of the viewer when Look At Camera is active.")]
    private Vector3 cameraRelativeOffset = new Vector3(0f, 0f, 0.6f);
    [SerializeField] private bool faceCamera = true;

    private Material _materialInstance;
    private bool _loggedMissingTexture;

    private void Reset()
    {
        imageRetriever = GetComponent<LeapImageRetriever>();
        targetRenderer = GetComponent<Renderer>();
    }

    private void Awake()
    {
        CacheDependencies();
        EnsureUnlitShader();
    }

    private void CacheDependencies()
    {
        if (imageRetriever == null)
        {
            imageRetriever = GetComponent<LeapImageRetriever>();
        }

        if (targetRenderer == null)
        {
            targetRenderer = GetComponent<Renderer>();
        }

        if (_materialInstance == null && targetRenderer != null)
        {
            _materialInstance = targetRenderer.material;
        }
    }

    private void EnsureUnlitShader()
    {
        if (_materialInstance == null)
        {
            return;
        }

        // Prefer Ultraleap IR shader that maps Alpha8 -> grayscale.
        const string kIrShader = "Unlit/LeapIRAlpha";
        var shader = _materialInstance.shader;
        if (shader == null || shader.name != kIrShader)
        {
            var ir = Shader.Find(kIrShader);
            if (ir != null)
            {
                _materialInstance.shader = ir;
            }
        }

        // Default tint to white so grayscale is not tinted.
        if (_materialInstance.HasProperty("_Color"))
        {
            _materialInstance.SetColor("_Color", Color.white);
        }
    }

    private void LateUpdate()
    {
        CacheDependencies();

        if (faceCamera)
        {
            if (lookAtCamera == null && Camera.main != null)
            {
                lookAtCamera = Camera.main.transform;
            }

            if (lookAtCamera != null)
            {
                transform.position = lookAtCamera.TransformPoint(cameraRelativeOffset);
                var toCamera = lookAtCamera.position - transform.position;
                if (toCamera.sqrMagnitude > 0.0001f)
                {
                    transform.rotation = Quaternion.LookRotation(toCamera, lookAtCamera.up);
                }
            }
        }

        if (_materialInstance == null || imageRetriever == null)
        {
            return;
        }

        var combinedTexture = imageRetriever.TextureData?.TextureData?.CombinedTexture;

        _loggedMissingTexture = false;
        _materialInstance.SetTexture(MainTexId, combinedTexture);
        ApplyEyeSampling();
    }

    private void ApplyEyeSampling()
    {
        Vector2 lScale, lOffset, rScale, rOffset;
        if (invertV)
        {
            lScale = new Vector2(1f, -0.5f);
            lOffset = new Vector2(0f, 1f);
            rScale = new Vector2(1f, -0.5f);
            rOffset = new Vector2(0f, 0.5f);
        }
        else
        {
            lScale = new Vector2(1f, 0.5f);
            lOffset = new Vector2(0f, 0.5f);
            rScale = new Vector2(1f, 0.5f);
            rOffset = new Vector2(0f, 0f);
        }

        if (swapEyes)
        {
            var ts = lScale; var to = lOffset;
            lScale = rScale; lOffset = rOffset;
            rScale = ts; rOffset = to;
        }

        switch (eyeToDisplay)
        {
            case EyeSelection.Left:
                _materialInstance.mainTextureScale = lScale;
                _materialInstance.mainTextureOffset = lOffset;
                break;
            case EyeSelection.Right:
                _materialInstance.mainTextureScale = rScale;
                _materialInstance.mainTextureOffset = rOffset;
                break;
            default:
                _materialInstance.mainTextureScale = Vector2.one;
                _materialInstance.mainTextureOffset = Vector2.zero;
                break;
        }
    }

    private void OnDestroy()
    {
        if (_materialInstance != null)
        {
            Destroy(_materialInstance);
        }
    }
}
