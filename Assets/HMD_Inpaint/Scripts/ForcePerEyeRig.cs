using UnityEngine;

// Attach this to the OVRCameraRig (scene instance). It forces per-eye cameras at runtime,
// disables the center-eye camera, and configures each eye camera to render only its own Output layer.
[DefaultExecutionOrder(-900)]
public sealed class ForcePerEyeRig : MonoBehaviour
{
    private OVRCameraRig _rig;

    private void Awake()
    {
        _rig = GetComponent<OVRCameraRig>();
        if (_rig == null)
        {
            _rig = FindObjectOfType<OVRCameraRig>();
        }
        Apply();
    }

    private void OnEnable() { Apply(); }
    private void Start()    { Apply(); }

    private void Apply()
    {
        if (_rig == null) return;

        // 1) Force per-eye cameras
        _rig.usePerEyeCameras = true;

        // 2) Enable center-eye camera to display left eye inpainting result to both eyes
        var centerCam = FindChildCamera(_rig.transform, "CenterEyeAnchor");
        if (centerCam != null) centerCam.enabled = true;

        var leftCam  = _rig.leftEyeCamera;
        var rightCam = _rig.rightEyeCamera;
        if (leftCam  != null) leftCam.enabled  = true;
        if (rightCam != null) rightCam.enabled = false;  // Disable right eye camera

        // 3) Center camera shows left output layer
        int leftOut  = LayerMask.NameToLayer("LeftOutput");
        int rightOut = LayerMask.NameToLayer("RightOutput");

        if (centerCam != null)
        {
            int m = centerCam.cullingMask;
            if (leftOut  >= 0)  m |=  (1 << leftOut);   // include left output
            if (rightOut >= 0)  m &= ~(1 << rightOut);  // exclude right output
            centerCam.cullingMask = m;
        }

        if (leftCam != null)
        {
            int m = leftCam.cullingMask;
            if (leftOut  >= 0)  m |=  (1 << leftOut);   // include left output
            if (rightOut >= 0)  m &= ~(1 << rightOut);  // exclude right output
            leftCam.cullingMask = m;
        }
    }

    private static Camera FindChildCamera(Transform root, string name)
    {
        var t = FindChild(root, name);
        return t != null ? t.GetComponent<Camera>() : null;
    }

    private static Transform FindChild(Transform root, string name)
    {
        if (root == null) return null;
        if (root.name == name) return root;
        for (int i = 0; i < root.childCount; i++)
        {
            var c = root.GetChild(i);
            var f = FindChild(c, name);
            if (f != null) return f;
        }
        return null;
    }
}

