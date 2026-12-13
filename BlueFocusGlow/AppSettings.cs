using System.Drawing;
using System.Text.Json;

namespace BlueFocusGlow;

public enum GlowStyle
{
    AmbientSoft = 0,
    FocusFrame = 1
}

public sealed record BluePreset(
    string Name,
    string Subtitle,
    string HexColor
)
{
    public Color ToColor() => ColorTranslator.FromHtml(HexColor);
}

public sealed class AppSettings
{
    public bool IsEnabled { get; set; } = true;
    public int PresetIndex { get; set; } = 0;
    public string CustomColorHex { get; set; } = "#4DA3FF";
    public int IntensityPercent { get; set; } = 55;
    public int SpreadPixels { get; set; } = 95;
    public GlowStyle Style { get; set; } = GlowStyle.AmbientSoft;
    public bool BreathingEnabled { get; set; } = false;
    public bool ExcludeFromCapture { get; set; } = false;
    public bool AllMonitors { get; set; } = true;

    public static readonly IReadOnlyList<BluePreset> Presets = new List<BluePreset>
    {
        new(
            "Xanh Bầu Trời Dịu",
            "Tươi mát, cân bằng — giúp tỉnh táo và thoải mái khi học lâu",
            "#4DA3FF"
        ),
        new(
            "Xanh Đại Dương Êm",
            "Pha sắc ngọc dịu mắt — giảm mỏi mắt khi đọc tài liệu dài",
            "#38BDF8"
        ),
        new(
            "Xanh Băng Bắc Âu",
            "Trầm tĩnh, ít chói — lý tưởng cho không gian tập trung sâu",
            "#6E9ECF"
        ),
        new(
            "Xanh Hoàng Hôn Đêm",
            "Xanh ánh tím êm dịu — nhẹ nhàng khi học bài buổi tối",
            "#7AA2F7"
        ),
        new(
            "Xanh Ngọc Minh Mẫn",
            "Thanh mát, thư giãn — tạo cảm giác dễ chịu, bớt căng thẳng",
            "#4FD1C5"
        )
    };

    public Color GetActiveColor()
    {
        if (PresetIndex >= 0 && PresetIndex < Presets.Count)
        {
            return Presets[PresetIndex].ToColor();
        }

        try
        {
            return ColorTranslator.FromHtml(CustomColorHex);
        }
        catch
        {
            return Presets[0].ToColor();
        }
    }

    private static string GetSettingsPath()
    {
        string baseDir = AppContext.BaseDirectory;
        return Path.Combine(baseDir, "bluefocus_settings.json");
    }

    public static AppSettings Load()
    {
        try
        {
            string path = GetSettingsPath();
            if (File.Exists(path))
            {
                string json = File.ReadAllText(path);
                var loaded = JsonSerializer.Deserialize<AppSettings>(json);
                if (loaded is not null)
                {
                    loaded.IntensityPercent = Math.Clamp(loaded.IntensityPercent, 10, 100);
                    loaded.SpreadPixels = Math.Clamp(loaded.SpreadPixels, 20, 260);
                    return loaded;
                }
            }
        }
        catch
        {
            // Ignore malformed settings and use comfortable defaults
        }

        return new AppSettings();
    }

    public void Save()
    {
        try
        {
            string path = GetSettingsPath();
            var options = new JsonSerializerOptions { WriteIndented = true };
            File.WriteAllText(path, JsonSerializer.Serialize(this, options));
        }
        catch
        {
            // Non-fatal if directory is read-only
        }
    }
}
