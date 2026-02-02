using UnityEngine;
using System.Collections.Generic;
using System.Text;
using System.IO;
using System;

/// <summary>
/// System B 性能日誌記錄器
/// 統計從 Send Image 到 Receive Image 的往返延遲 (Latency)、吞吐量 (Throughput) 和 FPS
/// 導出兩種 CSV：
/// 1. 與 System A 兼容的 FPS 折線圖數據 (Time, FPS)
/// 2. 詳細的每幀往返時間記錄 (用於與 Server 端數據合併計算耗時分解)
/// </summary>
public class SystemBPerformanceLogger : MonoBehaviour
{
    [Header("記錄設置")]
    [SerializeField] private float recordInterval = 0.2f;
    [SerializeField] private bool enableLogging = true;

    [Header("導出設置")]
    [SerializeField] private string fpsFileName = "SystemB_FPS_Log.csv";
    [SerializeField] private string detailFileName = "SystemB_RTT_Detail.csv";
    [SerializeField] private string exportPath = @"E:\SaitamaUniversity\Lab\Research\Haptic-Retargeting in AR (MetaQuest)\Experiment\SystemB\SystemB_FPS\Optimization";

    [Header("監控目標（自動檢測）")]
    [SerializeField] private PassthroughFrameSender passthroughSender;
    [SerializeField] private UltraleapFrameSender ultraleapSender;
    [SerializeField] private PassthroughFrameReceiver receiver;

    private List<FpsData> fpsDataList = new List<FpsData>();
    private float timeSinceLastRecord = 0f;
    private float sessionStartTime = 0f;
    private int framesInInterval = 0;
    private float totalLatencyInInterval = 0f;

    private List<FrameDetail> frameDetailList = new List<FrameDetail>();
    private int globalFrameIndex = 0;

    private struct FpsData
    {
        public float elapsedTime;
        public float fps;

        public FpsData(float time, float fpsValue)
        {
            elapsedTime = time;
            fps = fpsValue;
        }
    }

    private struct FrameDetail
    {
        public int frameIndex;
        public float timestamp;
        public float rttMs;

        public FrameDetail(int idx, float ts, float rtt)
        {
            frameIndex = idx;
            timestamp = ts;
            rttMs = rtt;
        }
    }

    private void Start()
    {
        sessionStartTime = Time.realtimeSinceStartup;
        timeSinceLastRecord = 0f;
        framesInInterval = 0;
        totalLatencyInInterval = 0f;
        globalFrameIndex = 0;

        AutoDetectComponents();

        Debug.Log($"[SystemBPerformanceLogger] 性能日誌記錄已啟動，記錄間隔: {recordInterval}秒");
        Debug.Log($"[SystemBPerformanceLogger] PassthroughSender: {passthroughSender != null}, UltraleapSender: {ultraleapSender != null}");
        Debug.Log($"[SystemBPerformanceLogger] FPS導出: {fpsFileName}, 詳細導出: {detailFileName}");
    }

    private void AutoDetectComponents()
    {
        if (passthroughSender == null)
            passthroughSender = FindObjectOfType<PassthroughFrameSender>();

        if (ultraleapSender == null)
            ultraleapSender = FindObjectOfType<UltraleapFrameSender>();

        if (receiver == null)
            receiver = FindObjectOfType<PassthroughFrameReceiver>();
    }

    /// <summary>
    /// 記錄一次往返延遲（由 Sender 腳本調用）
    /// </summary>
    public void RecordRoundTripLatency(float latencyMs)
    {
        if (!enableLogging)
            return;

        if (globalFrameIndex % 10 == 0)
        {
            Debug.Log($"[SystemBPerformanceLogger] RecordRTT: latencyMs={latencyMs:F2}ms (frame {globalFrameIndex})");
        }

        float currentTimestamp = Time.realtimeSinceStartup - sessionStartTime;
        frameDetailList.Add(new FrameDetail(globalFrameIndex, currentTimestamp, latencyMs));
        globalFrameIndex++;

        totalLatencyInInterval += latencyMs;
        framesInInterval++;
    }

    private void Update()
    {
        if (!enableLogging)
            return;

        timeSinceLastRecord += Time.unscaledDeltaTime;

        if (timeSinceLastRecord >= recordInterval && framesInInterval > 0)
        {
            float avgLatencyMs = totalLatencyInInterval / framesInInterval;
            float avgFps = avgLatencyMs > 0 ? 1000.0f / avgLatencyMs : 0f;

            Debug.Log($"[SystemBPerformanceLogger] frames={framesInInterval}, totalLatency={totalLatencyInInterval:F2}ms, avgLatency={avgLatencyMs:F2}ms, FPS={avgFps:F2}");

            float currentTime = Time.realtimeSinceStartup - sessionStartTime;
            fpsDataList.Add(new FpsData(currentTime, avgFps));

            timeSinceLastRecord = 0f;
            framesInInterval = 0;
            totalLatencyInInterval = 0f;
        }
    }

    private void ExportAllData()
    {
        ExportFpsCSV();
        ExportDetailCSV();
    }

    private void ExportFpsCSV()
    {
        if (fpsDataList.Count == 0)
        {
            Debug.LogWarning("[SystemBPerformanceLogger] 沒有FPS數據可導出");
            return;
        }

        try
        {
            StringBuilder csvContent = new StringBuilder();
            csvContent.AppendLine("Time (s),FPS");

            foreach (var data in fpsDataList)
            {
                csvContent.AppendLine($"{data.elapsedTime:F4},{data.fps:F2}");
            }

            string filePath = Path.Combine(exportPath, fpsFileName);
            filePath = Path.GetFullPath(filePath);

            string directory = Path.GetDirectoryName(filePath);
            if (!Directory.Exists(directory))
            {
                Directory.CreateDirectory(directory);
            }

            File.WriteAllText(filePath, csvContent.ToString());

            float totalFps = 0f;
            float minFps = float.MaxValue;
            float maxFps = float.MinValue;

            foreach (var data in fpsDataList)
            {
                totalFps += data.fps;
                minFps = Mathf.Min(minFps, data.fps);
                maxFps = Mathf.Max(maxFps, data.fps);
            }

            float avgFps = totalFps / fpsDataList.Count;

            Debug.Log($"[SystemBPerformanceLogger] FPS數據已導出到: {filePath}");
            Debug.Log($"[SystemBPerformanceLogger] FPS統計: 平均={avgFps:F2}, 最小={minFps:F2}, 最大={maxFps:F2}, 記錄數={fpsDataList.Count}");
        }
        catch (Exception ex)
        {
            Debug.LogError($"[SystemBPerformanceLogger] 導出FPS CSV時出錯: {ex.Message}");
        }
    }

    private void ExportDetailCSV()
    {
        if (frameDetailList.Count == 0)
        {
            Debug.LogWarning("[SystemBPerformanceLogger] 沒有詳細數據可導出");
            return;
        }

        try
        {
            StringBuilder csvContent = new StringBuilder();
            csvContent.AppendLine("FrameIndex,Timestamp (s),RTT (ms)");

            foreach (var data in frameDetailList)
            {
                csvContent.AppendLine($"{data.frameIndex},{data.timestamp:F6},{data.rttMs:F2}");
            }

            string filePath = Path.Combine(exportPath, detailFileName);
            filePath = Path.GetFullPath(filePath);

            string directory = Path.GetDirectoryName(filePath);
            if (!Directory.Exists(directory))
            {
                Directory.CreateDirectory(directory);
            }

            File.WriteAllText(filePath, csvContent.ToString());

            float totalRtt = 0f;
            float minRtt = float.MaxValue;
            float maxRtt = float.MinValue;

            foreach (var data in frameDetailList)
            {
                totalRtt += data.rttMs;
                minRtt = Mathf.Min(minRtt, data.rttMs);
                maxRtt = Mathf.Max(maxRtt, data.rttMs);
            }

            float avgRtt = totalRtt / frameDetailList.Count;

            Debug.Log($"[SystemBPerformanceLogger] 詳細數據已導出到: {filePath}");
            Debug.Log($"[SystemBPerformanceLogger] RTT統計: 平均={avgRtt:F2}ms, 最小={minRtt:F2}ms, 最大={maxRtt:F2}ms, 總幀數={frameDetailList.Count}");
        }
        catch (Exception ex)
        {
            Debug.LogError($"[SystemBPerformanceLogger] 導出詳細CSV時出錯: {ex.Message}");
        }
    }

    public void ClearData()
    {
        fpsDataList.Clear();
        frameDetailList.Clear();
        timeSinceLastRecord = 0f;
        framesInInterval = 0;
        totalLatencyInInterval = 0f;
        globalFrameIndex = 0;
        sessionStartTime = Time.realtimeSinceStartup;
        Debug.Log("[SystemBPerformanceLogger] 性能數據已清空");
    }

    public void ManualExport()
    {
        ExportAllData();
    }

    public int GetFpsDataCount()
    {
        return fpsDataList.Count;
    }

    public int GetTotalFrameCount()
    {
        return frameDetailList.Count;
    }

    private void OnApplicationQuit()
    {
        ExportAllData();
    }
}
