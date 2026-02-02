using UnityEngine;

namespace PassthroughCameraSamples
{
    /// <summary>
    /// Utility class for passthrough camera operations.
    /// </summary>
    public static class PassthroughCameraUtils
    {
        /// <summary>
        /// Camera intrinsics data structure.
        /// </summary>
        public struct CameraIntrinsics
        {
            public Vector2 FocalLength;
            public Vector2 PrincipalPoint;
            public Vector2Int Resolution;
        }

        /// <summary>
        /// Gets the camera intrinsics for the specified eye.
        /// </summary>
        public static CameraIntrinsics GetCameraIntrinsics(PassthroughCameraEye eye)
        {
            // Return default intrinsics - these would normally come from the device
            return new CameraIntrinsics
            {
                FocalLength = new Vector2(800f, 800f),
                PrincipalPoint = new Vector2(400f, 300f),
                Resolution = new Vector2Int(800, 600)
            };
        }
    }
}
