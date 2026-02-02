using UnityEngine;
using System.Collections.Generic;
using System.Text;
using System.IO;

/// <summary>
/// System A 性能日志记录器
/// 实时计算平均 FPS 并定期记录到 CSV 文件
/// </summary>
public class SystemAPerformanceLogger : MonoBehaviour
{
    [Header("记录设置")]
    [SerializeField] private float recordInterval = 0.2f; // 每隔0.2秒记录一次
    [SerializeField] private bool enableLogging = true;

    [Header("导出设置")]
    [SerializeField] private string csvFileName = "SystemA_FPS_Log.csv";
    [SerializeField] private string exportPath = @"C:\Users\39241\Desktop\Experiment\SystemA";

    private List<PerformanceData> performanceDataList = new List<PerformanceData>();
    private float timeSinceLastRecord = 0f;
    private float sessionStartTime = 0f;
    private int framesInInterval = 0;

    /// <summary>
    /// 性能数据结构
    /// </summary>
    private struct PerformanceData
    {
        public float elapsedTime;
        public float fps;

        public PerformanceData(float time, float fpsValue)
        {
            elapsedTime = time;
            fps = fpsValue;
        }
    }

    private void Start()
    {
        sessionStartTime = Time.realtimeSinceStartup;
        timeSinceLastRecord = 0f;
        framesInInterval = 0;
        Debug.Log($"[SystemAPerformanceLogger] 性能日志记录已启动，记录间隔: {recordInterval}秒");
    }

    private void Update()
    {
        if (!enableLogging)
            return;

        // 每一帧都累加时间，并计数
        timeSinceLastRecord += Time.unscaledDeltaTime;
        framesInInterval++; // 每一帧 +1

        // 每隔 recordInterval 秒记录一次数据
        if (timeSinceLastRecord >= recordInterval)
        {
            // 计算平均帧率
            // 平均 FPS = 这段时间跑的总帧数 / 这段时间的总秒数
            float avgFps = framesInInterval / timeSinceLastRecord;
            
            float currentTime = Time.realtimeSinceStartup - sessionStartTime;
            performanceDataList.Add(new PerformanceData(currentTime, avgFps));

            // 重置计数器
            timeSinceLastRecord = 0f;
            framesInInterval = 0;
        }
    }

    /// <summary>
    /// 导出性能数据到CSV文件
    /// </summary>
    private void ExportToCSV()
    {
        if (performanceDataList.Count == 0)
        {
            Debug.LogWarning("[SystemAPerformanceLogger] 没有性能数据可导出");
            return;
        }

        try
        {
            // 构建CSV内容
            StringBuilder csvContent = new StringBuilder();
            
            // 写入表头
            csvContent.AppendLine("Time (s),FPS");

            // 写入数据行
            foreach (var data in performanceDataList)
            {
                csvContent.AppendLine($"{data.elapsedTime:F4},{data.fps:F2}");
            }

            // 确定文件路径
            string filePath = Path.Combine(exportPath, csvFileName);
            filePath = Path.GetFullPath(filePath); // 规范化路径

            // 确保目录存在
            string directory = Path.GetDirectoryName(filePath);
            if (!Directory.Exists(directory))
            {
                Directory.CreateDirectory(directory);
            }

            // 写入文件
            File.WriteAllText(filePath, csvContent.ToString());

            Debug.Log($"[SystemAPerformanceLogger] 性能数据已导出到: {filePath}");
            Debug.Log($"[SystemAPerformanceLogger] 总记录数: {performanceDataList.Count}");
            
            // 计算统计信息
            float avgFps = 0f;
            float minFps = float.MaxValue;
            float maxFps = float.MinValue;

            foreach (var data in performanceDataList)
            {
                avgFps += data.fps;
                minFps = Mathf.Min(minFps, data.fps);
                maxFps = Mathf.Max(maxFps, data.fps);
            }

            avgFps /= performanceDataList.Count;

            Debug.Log($"[SystemAPerformanceLogger] 统计信息:");
            Debug.Log($"  平均 FPS: {avgFps:F2}");
            Debug.Log($"  最小 FPS: {minFps:F2}");
            Debug.Log($"  最大 FPS: {maxFps:F2}");
        }
        catch (System.Exception ex)
        {
            Debug.LogError($"[SystemAPerformanceLogger] 导出CSV文件时出错: {ex.Message}");
        }
    }

    /// <summary>
    /// 清空记录的数据
    /// </summary>
    public void ClearData()
    {
        performanceDataList.Clear();
        timeSinceLastRecord = 0f;
        framesInInterval = 0;
        sessionStartTime = Time.realtimeSinceStartup;
        Debug.Log("[SystemAPerformanceLogger] 性能数据已清空");
    }

    /// <summary>
    /// 手动导出数据（可在运行时调用）
    /// </summary>
    public void ManualExport()
    {
        ExportToCSV();
    }

    /// <summary>
    /// 获取当前记录的数据点数量
    /// </summary>
    public int GetDataPointCount()
    {
        return performanceDataList.Count;
    }

    private void OnApplicationQuit()
    {
        // 应用退出时自动导出数据
        ExportToCSV();
    }
}
