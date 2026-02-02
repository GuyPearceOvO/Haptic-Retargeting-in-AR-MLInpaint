using UnityEngine;

namespace PassthroughCameraSamples
{
    /// <summary>
    /// Manages WebCamTexture for passthrough camera feed.
    /// </summary>
    public class WebCamTextureManager : MonoBehaviour
    {
        [SerializeField]
        private PassthroughCameraEye m_eye = PassthroughCameraEye.Left;

        private WebCamTexture _webCamTexture;

        public PassthroughCameraEye Eye => m_eye;
        public WebCamTexture WebCamTexture => _webCamTexture;

        private void Start()
        {
            // Initialize WebCamTexture if needed
            if (_webCamTexture == null && WebCamTexture.devices.Length > 0)
            {
                _webCamTexture = new WebCamTexture(WebCamTexture.devices[0].name);
                _webCamTexture.Play();
            }
        }

        private void OnDestroy()
        {
            if (_webCamTexture != null)
            {
                _webCamTexture.Stop();
                Destroy(_webCamTexture);
            }
        }
    }
}
