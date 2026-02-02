using UnityEngine;
using HR_Toolkit;

public class ExperimentResetController : MonoBehaviour
{
    [Header("Reset Input")]
    public KeyCode resetKey = KeyCode.R;

    [Tooltip("If true, end redirection immediately without moving the virtual hand.")]
    public bool cancelRedirectionOnly = true;

    private void Update()
    {
        if (!Input.GetKeyDown(resetKey))
        {
            return;
        }

        if (RedirectionManager.instance == null)
        {
            Debug.LogWarning("[ExperimentResetController] RedirectionManager.instance is null.");
            return;
        }

        // Cancel redirection without warping the hand to any reset position.
        if (RedirectionManager.instance.target != null)
        {
            RedirectionManager.instance.target.EndRedirection();
        }

        RedirectionManager.instance.ResetTarget();
    }
}
