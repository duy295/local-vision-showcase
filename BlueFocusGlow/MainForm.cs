using System.Drawing;
using System.Drawing.Drawing2D;
using System.Reflection;

namespace BlueFocusGlow;

public sealed class MainForm : Form
{
    private const int HotkeyId = 0xBF01;
    private const uint ModShift = 0x0004;
    private const uint VkB = 0x42;

    private static readonly Color BgDark = Color.FromArgb(15, 23, 42);
    private static readonly Color CardBg = Color.FromArgb(30, 41, 59);
    private static readonly Color CardBorder = Color.FromArgb(51, 65, 85);
    private static readonly Color TextPrimary = Color.FromArgb(241, 245, 249);
    private static readonly Color TextMuted = Color.FromArgb(148, 163, 184);

    private readonly AppSettings _settings;
    private readonly GlowOverlayManager _overlayManager;
    private readonly NotifyIcon _trayIcon;
    private readonly ContextMenuStrip _trayMenu;
    private readonly ToolStripMenuItem _trayToggleItem;

    private readonly Panel _previewBanner;
    private readonly Button _toggleButton;
    private readonly Label _statusLabel;
    private readonly Label _hotkeyHintLabel;
    private readonly Label _presetDescLabel;
    private readonly List<Button> _presetButtons = new();
    private readonly Button _customColorButton;
    private readonly RadioButton _styleAmbientRadio;
    private readonly RadioButton _styleFrameRadio;
    private readonly TrackBar _intensitySlider;
    private readonly Label _intensityValueLabel;
    private readonly TrackBar _spreadSlider;
    private readonly Label _spreadValueLabel;
    private readonly CheckBox _breathingCheck;
    private readonly CheckBox _excludeCaptureCheck;
    private readonly CheckBox _allMonitorsCheck;

    private Icon? _currentIcon;
    private string _activeHotkeyText = "Ctrl + Alt + B";
    private bool _hotkeyRegistered;
    private bool _allowExit;
    private bool _trayHintShown;
    private bool _suppressEvents;

    public MainForm(AppSettings settings, GlowOverlayManager overlayManager, bool smokeTestMode = false)
    {
        _settings = settings;
        _overlayManager = overlayManager;

        SuspendLayout();

        Font = new Font("Segoe UI", 9.5f, FontStyle.Regular);
        BackColor = BgDark;
        ForeColor = TextPrimary;
        Text = "BlueFocus — Viền Xanh Tập Trung Học Bài";
        FormBorderStyle = FormBorderStyle.FixedSingle;
        MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;

        var rootScroll = new Panel
        {
            Dock = DockStyle.Fill,
            AutoScroll = true,
            Padding = new Padding(16, 12, 16, 12),
            BackColor = BgDark
        };

        var mainLayout = new TableLayoutPanel
        {
            Dock = DockStyle.Top,
            AutoSize = true,
            AutoSizeMode = AutoSizeMode.GrowAndShrink,
            ColumnCount = 1,
            BackColor = BgDark
        };
        mainLayout.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100f));

        // 1. Header + Live Mini Monitor Preview + Big Toggle Button
        var headerCard = CreateCardPanel();
        var headerTable = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            AutoSize = true,
            ColumnCount = 2,
            BackColor = CardBg
        };
        headerTable.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
        headerTable.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100f));

        _previewBanner = new DoubleBufferedPanel
        {
            Size = new Size(108, 74),
            Margin = new Padding(0, 4, 14, 4),
            BackColor = Color.FromArgb(11, 17, 32)
        };
        _previewBanner.Paint += OnPreviewBannerPaint;

        var headerRight = new FlowLayoutPanel
        {
            Dock = DockStyle.Fill,
            AutoSize = true,
            FlowDirection = FlowDirection.TopDown,
            WrapContents = false,
            BackColor = CardBg,
            Margin = new Padding(0)
        };

        var titleLabel = new Label
        {
            Text = "Viền Xanh Tập Trung Học Bài",
            Font = new Font("Segoe UI Semibold", 12.5f, FontStyle.Bold),
            ForeColor = TextPrimary,
            AutoSize = true,
            Margin = new Padding(0, 0, 0, 3)
        };

        _statusLabel = new Label
        {
            Text = "● Đang bật ánh sáng xanh dịu mắt",
            Font = new Font("Segoe UI", 9.25f, FontStyle.Regular),
            ForeColor = Color.FromArgb(125, 211, 252),
            AutoSize = true,
            Margin = new Padding(0, 0, 0, 2)
        };

        _hotkeyHintLabel = new Label
        {
            Text = "Bật/tắt nhanh mọi lúc: Ctrl + Alt + B",
            Font = new Font("Segoe UI", 8.5f, FontStyle.Regular),
            ForeColor = TextMuted,
            AutoSize = true,
            Margin = new Padding(0, 0, 0, 8)
        };

        _toggleButton = new Button
        {
            Text = "TẮT VIỀN XANH",
            AutoSize = true,
            MinimumSize = new Size(250, 38),
            Padding = new Padding(14, 4, 14, 4),
            FlatStyle = FlatStyle.Flat,
            Font = new Font("Segoe UI Semibold", 9.5f, FontStyle.Bold),
            Cursor = Cursors.Hand,
            Margin = new Padding(0, 2, 0, 0)
        };
        _toggleButton.FlatAppearance.BorderSize = 1;
        _toggleButton.Click += (_, _) => ToggleGlow();

        headerRight.Controls.Add(titleLabel);
        headerRight.Controls.Add(_statusLabel);
        headerRight.Controls.Add(_hotkeyHintLabel);
        headerRight.Controls.Add(_toggleButton);

        headerTable.Controls.Add(_previewBanner, 0, 0);
        headerTable.Controls.Add(headerRight, 1, 0);
        headerCard.Controls.Add(headerTable);
        mainLayout.Controls.Add(headerCard);

        // 2. Color Presets Card
        var colorCard = CreateCardPanel();
        var colorFlow = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            AutoSize = true,
            ColumnCount = 1,
            BackColor = CardBg
        };
        colorFlow.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100f));

        colorFlow.Controls.Add(CreateSectionTitle("1. Chọn sắc xanh dương dễ chịu cho mắt"));

        var swatchGrid = new TableLayoutPanel
        {
            Dock = DockStyle.Top,
            AutoSize = true,
            ColumnCount = 3,
            RowCount = 2,
            BackColor = CardBg,
            Margin = new Padding(0, 4, 0, 6)
        };
        swatchGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 33.33f));
        swatchGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 33.33f));
        swatchGrid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 33.34f));

        for (int i = 0; i < AppSettings.Presets.Count; i++)
        {
            int idx = i;
            BluePreset preset = AppSettings.Presets[i];
            var btn = CreateColorSwatchButton(preset.Name, preset.ToColor());
            btn.Dock = DockStyle.Fill;
            btn.Click += (_, _) => SelectPreset(idx);
            _presetButtons.Add(btn);
            swatchGrid.Controls.Add(btn, i % 3, i / 3);
        }

        _customColorButton = CreateColorSwatchButton("Tự chọn màu...", ColorTranslator.FromHtml(_settings.CustomColorHex));
        _customColorButton.Dock = DockStyle.Fill;
        _customColorButton.Click += OnPickCustomColor;
        swatchGrid.Controls.Add(_customColorButton, 2, 1);

        _presetDescLabel = new Label
        {
            Text = "",
            Dock = DockStyle.Top,
            Font = new Font("Segoe UI", 8.75f, FontStyle.Italic),
            ForeColor = Color.FromArgb(186, 230, 253),
            AutoSize = true,
            Margin = new Padding(2, 2, 0, 0)
        };

        colorFlow.Controls.Add(swatchGrid);
        colorFlow.Controls.Add(_presetDescLabel);
        colorCard.Controls.Add(colorFlow);
        mainLayout.Controls.Add(colorCard);

        // 3. Glow Style + Sliders Card
        var adjustCard = CreateCardPanel();
        var adjustTable = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            AutoSize = true,
            ColumnCount = 1,
            BackColor = CardBg
        };
        adjustTable.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100f));

        adjustTable.Controls.Add(CreateSectionTitle("2. Kiểu vết màu & độ lan tỏa quanh màn hình"));

        var stylePanel = new FlowLayoutPanel
        {
            Dock = DockStyle.Top,
            AutoSize = true,
            FlowDirection = FlowDirection.LeftToRight,
            WrapContents = true,
            BackColor = CardBg,
            Margin = new Padding(0, 4, 0, 10)
        };

        _styleAmbientRadio = new RadioButton
        {
            Text = "Ánh sáng lan tỏa dịu (Mặc định)",
            AutoSize = true,
            ForeColor = TextPrimary,
            BackColor = CardBg,
            Cursor = Cursors.Hand,
            Margin = new Padding(2, 2, 18, 2)
        };
        _styleAmbientRadio.CheckedChanged += OnStyleChanged;

        _styleFrameRadio = new RadioButton
        {
            Text = "Khung viền bo góc sắc nét",
            AutoSize = true,
            ForeColor = TextPrimary,
            BackColor = CardBg,
            Cursor = Cursors.Hand,
            Margin = new Padding(2, 2, 0, 2)
        };
        _styleFrameRadio.CheckedChanged += OnStyleChanged;

        stylePanel.Controls.Add(_styleAmbientRadio);
        stylePanel.Controls.Add(_styleFrameRadio);
        adjustTable.Controls.Add(stylePanel);

        // Intensity Slider
        adjustTable.Controls.Add(CreateSliderHeader("Độ đậm ánh sáng xanh:", out _intensityValueLabel));
        _intensitySlider = new TrackBar
        {
            Dock = DockStyle.Top,
            Minimum = 10,
            Maximum = 100,
            TickFrequency = 10,
            SmallChange = 5,
            LargeChange = 10,
            Value = Math.Clamp(_settings.IntensityPercent, 10, 100),
            BackColor = CardBg,
            AutoSize = false,
            Height = 28,
            TickStyle = TickStyle.None,
            Margin = new Padding(0, 0, 0, 4)
        };
        _intensitySlider.Scroll += OnSlidersChanged;
        _intensitySlider.ValueChanged += OnSlidersChanged;
        adjustTable.Controls.Add(_intensitySlider);

        // Spread Slider
        adjustTable.Controls.Add(CreateSliderHeader("Độ rộng vết màu lan vào màn hình:", out _spreadValueLabel));
        _spreadSlider = new TrackBar
        {
            Dock = DockStyle.Top,
            Minimum = 25,
            Maximum = 220,
            TickFrequency = 20,
            SmallChange = 5,
            LargeChange = 20,
            Value = Math.Clamp(_settings.SpreadPixels, 25, 220),
            BackColor = CardBg,
            AutoSize = false,
            Height = 28,
            TickStyle = TickStyle.None,
            Margin = new Padding(0, 0, 0, 0)
        };
        _spreadSlider.Scroll += OnSlidersChanged;
        _spreadSlider.ValueChanged += OnSlidersChanged;
        adjustTable.Controls.Add(_spreadSlider);

        adjustCard.Controls.Add(adjustTable);
        mainLayout.Controls.Add(adjustCard);

        // 4. Comfort & Study Options Card
        var optionsCard = CreateCardPanel();
        var optionsFlow = new FlowLayoutPanel
        {
            Dock = DockStyle.Fill,
            AutoSize = true,
            FlowDirection = FlowDirection.TopDown,
            WrapContents = false,
            BackColor = CardBg
        };

        optionsFlow.Controls.Add(CreateSectionTitle("3. Tiện ích hỗ trợ tập trung học tập"));

        _breathingCheck = new CheckBox
        {
            Text = "Hiệu ứng nhịp thở chậm thư giãn (chu kỳ 8 giây êm dịu)",
            AutoSize = true,
            ForeColor = TextPrimary,
            BackColor = CardBg,
            Cursor = Cursors.Hand,
            Margin = new Padding(2, 6, 0, 4)
        };
        _breathingCheck.CheckedChanged += OnOptionsChanged;

        _excludeCaptureCheck = new CheckBox
        {
            Text = "Ẩn vết xanh khi chụp ảnh màn hình tài liệu (Win + Shift + S)",
            AutoSize = true,
            ForeColor = TextPrimary,
            BackColor = CardBg,
            Cursor = Cursors.Hand,
            Margin = new Padding(2, 2, 0, 4)
        };
        _excludeCaptureCheck.CheckedChanged += OnOptionsChanged;

        _allMonitorsCheck = new CheckBox
        {
            Text = "Hiển thị trên tất cả màn hình đang kết nối",
            AutoSize = true,
            ForeColor = TextPrimary,
            BackColor = CardBg,
            Cursor = Cursors.Hand,
            Margin = new Padding(2, 2, 0, 2)
        };
        _allMonitorsCheck.CheckedChanged += OnOptionsChanged;

        optionsFlow.Controls.Add(_breathingCheck);
        optionsFlow.Controls.Add(_excludeCaptureCheck);
        optionsFlow.Controls.Add(_allMonitorsCheck);
        optionsCard.Controls.Add(optionsFlow);
        mainLayout.Controls.Add(optionsCard);

        // 5. Footer Buttons
        var footerFlow = new FlowLayoutPanel
        {
            Dock = DockStyle.Top,
            AutoSize = true,
            FlowDirection = FlowDirection.LeftToRight,
            WrapContents = true,
            BackColor = BgDark,
            Margin = new Padding(0, 4, 0, 4)
        };

        var shortcutBtn = CreateFooterButton("📌 Ghim ra Desktop", Color.FromArgb(30, 58, 138), Color.FromArgb(96, 165, 250));
        shortcutBtn.Click += (_, _) => CreateDesktopShortcut();

        var hideTrayBtn = CreateFooterButton("Thu gọn xuống khay", Color.FromArgb(30, 41, 59), CardBorder);
        hideTrayBtn.Click += (_, _) => HideToTray();

        var exitBtn = CreateFooterButton("Thoát hẳn", Color.FromArgb(69, 26, 35), Color.FromArgb(159, 18, 57));
        exitBtn.Click += (_, _) => ExitApplication();

        footerFlow.Controls.Add(shortcutBtn);
        footerFlow.Controls.Add(hideTrayBtn);
        footerFlow.Controls.Add(exitBtn);
        mainLayout.Controls.Add(footerFlow);

        rootScroll.Controls.Add(mainLayout);
        Controls.Add(rootScroll);

        ClientSize = new Size(600, 650);
        MinimumSize = new Size(560, 520);
        AutoScaleDimensions = new SizeF(96F, 96F);
        AutoScaleMode = AutoScaleMode.Dpi;
        ResumeLayout(performLayout: true);

        Load += (_, _) =>
        {
            int desiredHeight = mainLayout.PreferredSize.Height + rootScroll.Padding.Vertical + 4;
            int maxAllowed = (Screen.FromControl(this).WorkingArea.Height) - 64;
            ClientSize = new Size(ClientSize.Width, Math.Clamp(desiredHeight, 500, Math.Max(520, maxAllowed)));
            CenterToScreen();
        };

        // System Tray Menu & Icon
        _trayMenu = new ContextMenuStrip();
        _trayToggleItem = new ToolStripMenuItem("Bật / Tắt Viền Xanh", null, (_, _) => ToggleGlow())
        {
            Font = new Font("Segoe UI Semibold", 9f, FontStyle.Bold)
        };
        _trayMenu.Items.Add(_trayToggleItem);
        _trayMenu.Items.Add(new ToolStripSeparator());

        for (int i = 0; i < AppSettings.Presets.Count; i++)
        {
            int idx = i;
            _trayMenu.Items.Add($"Màu: {AppSettings.Presets[i].Name}", null, (_, _) => SelectPreset(idx));
        }

        _trayMenu.Items.Add(new ToolStripSeparator());
        _trayMenu.Items.Add("Mở bảng điều khiển", null, (_, _) => RestoreFromTray());
        _trayMenu.Items.Add("Thoát hẳn BlueFocus", null, (_, _) => ExitApplication());

        _trayIcon = new NotifyIcon
        {
            Text = "BlueFocus — Viền Xanh Tập Trung Học Bài",
            ContextMenuStrip = _trayMenu,
            Visible = !smokeTestMode
        };
        _trayIcon.MouseClick += (_, e) =>
        {
            if (e.Button == MouseButtons.Left)
            {
                RestoreFromTray();
            }
            else if (e.Button == MouseButtons.Middle)
            {
                ToggleGlow();
            }
        };

        SyncControlsFromSettings();
        RefreshVisualState();
    }

    protected override void OnHandleCreated(EventArgs e)
    {
        base.OnHandleCreated(e);
        RegisterGlobalShortcut();
    }

    private void RegisterGlobalShortcut()
    {
        if (_hotkeyRegistered || !IsHandleCreated)
            return;

        // Primary shortcut: Ctrl + Alt + B
        if (NativeMethods.RegisterHotKey(
            Handle,
            HotkeyId,
            NativeMethods.MOD_CONTROL | NativeMethods.MOD_ALT | NativeMethods.MOD_NOREPEAT,
            VkB))
        {
            _hotkeyRegistered = true;
            _activeHotkeyText = "Ctrl + Alt + B";
        }
        else if (NativeMethods.RegisterHotKey(
            Handle,
            HotkeyId,
            NativeMethods.MOD_CONTROL | ModShift | NativeMethods.MOD_NOREPEAT,
            VkB))
        {
            _hotkeyRegistered = true;
            _activeHotkeyText = "Ctrl + Shift + B";
        }

        _hotkeyHintLabel.Text = _hotkeyRegistered
            ? $"Phím tắt bật/tắt nhanh mọi lúc: {_activeHotkeyText}"
            : "Bật/tắt nhanh từ biểu tượng BlueFocus ở khay góc phải";
        _trayToggleItem.Text = _hotkeyRegistered
            ? $"Bật / Tắt Viền Xanh ({_activeHotkeyText})"
            : "Bật / Tắt Viền Xanh";

        RefreshVisualState();
    }

    protected override void WndProc(ref Message m)
    {
        if (m.Msg == NativeMethods.WM_HOTKEY && m.WParam.ToInt32() == HotkeyId)
        {
            ToggleGlow();
            return;
        }

        base.WndProc(ref m);
    }

    protected override void OnFormClosing(FormClosingEventArgs e)
    {
        if (!_allowExit && e.CloseReason == CloseReason.UserClosing)
        {
            e.Cancel = true;
            HideToTray();
            return;
        }

        if (_hotkeyRegistered && IsHandleCreated)
        {
            NativeMethods.UnregisterHotKey(Handle, HotkeyId);
            _hotkeyRegistered = false;
        }

        _trayIcon.Visible = false;
        base.OnFormClosing(e);
    }

    public void RestoreFromTray()
    {
        Show();
        if (WindowState == FormWindowState.Minimized)
        {
            WindowState = FormWindowState.Normal;
        }
        Activate();
    }

    private void HideToTray()
    {
        Hide();
        if (!_trayHintShown && _trayIcon.Visible)
        {
            _trayHintShown = true;
            _trayIcon.ShowBalloonTip(
                2500,
                "BlueFocus vẫn đang hoạt động",
                $"Nhấn {_activeHotkeyText} bất cứ lúc nào để bật/tắt viền xanh học bài!",
                ToolTipIcon.Info);
        }
    }

    public void ExitApplication()
    {
        _allowExit = true;
        _settings.Save();
        _trayIcon.Visible = false;
        _overlayManager.Dispose();
        Close();
        Application.Exit();
    }

    private void ToggleGlow()
    {
        _settings.IsEnabled = !_settings.IsEnabled;
        _settings.Save();
        _overlayManager.ApplySettings(_settings, immediate: false);
        RefreshVisualState();
    }

    private void SelectPreset(int index)
    {
        _settings.PresetIndex = index;
        if (!_settings.IsEnabled)
        {
            _settings.IsEnabled = true;
        }
        _settings.Save();
        _overlayManager.ApplySettings(_settings, immediate: false);
        RefreshVisualState();
    }

    private void OnPickCustomColor(object? sender, EventArgs e)
    {
        using var dialog = new ColorDialog
        {
            Color = _settings.GetActiveColor(),
            FullOpen = true
        };

        if (dialog.ShowDialog(this) == DialogResult.OK)
        {
            _settings.CustomColorHex = $"#{dialog.Color.R:X2}{dialog.Color.G:X2}{dialog.Color.B:X2}";
            _settings.PresetIndex = -1;
            _settings.IsEnabled = true;
            _settings.Save();

            UpdateSwatchDot(_customColorButton, dialog.Color);
            _overlayManager.ApplySettings(_settings, immediate: false);
            RefreshVisualState();
        }
    }

    private void OnStyleChanged(object? sender, EventArgs e)
    {
        if (_suppressEvents)
            return;

        _settings.Style = _styleFrameRadio.Checked ? GlowStyle.FocusFrame : GlowStyle.AmbientSoft;
        _settings.Save();
        _overlayManager.ApplySettings(_settings, immediate: true);
        _previewBanner.Invalidate();
    }

    private void OnSlidersChanged(object? sender, EventArgs e)
    {
        if (_suppressEvents)
            return;

        _settings.IntensityPercent = _intensitySlider.Value;
        _settings.SpreadPixels = _spreadSlider.Value;
        _intensityValueLabel.Text = $"{_settings.IntensityPercent}%";
        _spreadValueLabel.Text = $"{_settings.SpreadPixels} px";

        _settings.Save();
        _overlayManager.ApplySettings(_settings, immediate: true);
        _previewBanner.Invalidate();
    }

    private void OnOptionsChanged(object? sender, EventArgs e)
    {
        if (_suppressEvents)
            return;

        _settings.BreathingEnabled = _breathingCheck.Checked;
        _settings.ExcludeFromCapture = _excludeCaptureCheck.Checked;
        _settings.AllMonitors = _allMonitorsCheck.Checked;

        _settings.Save();
        _overlayManager.ApplySettings(_settings, immediate: false);
    }

    private void SyncControlsFromSettings()
    {
        _suppressEvents = true;
        try
        {
            _styleAmbientRadio.Checked = _settings.Style == GlowStyle.AmbientSoft;
            _styleFrameRadio.Checked = _settings.Style == GlowStyle.FocusFrame;
            _intensitySlider.Value = Math.Clamp(_settings.IntensityPercent, 10, 100);
            _spreadSlider.Value = Math.Clamp(_settings.SpreadPixels, 25, 220);
            _intensityValueLabel.Text = $"{_settings.IntensityPercent}%";
            _spreadValueLabel.Text = $"{_settings.SpreadPixels} px";
            _breathingCheck.Checked = _settings.BreathingEnabled;
            _excludeCaptureCheck.Checked = _settings.ExcludeFromCapture;
            _allMonitorsCheck.Checked = _settings.AllMonitors;
        }
        finally
        {
            _suppressEvents = false;
        }
    }

    private void RefreshVisualState()
    {
        Color activeColor = _settings.GetActiveColor();

        string shortcutSuffix = _hotkeyRegistered ? $"  ({_activeHotkeyText})" : "";
        if (_settings.IsEnabled)
        {
            _statusLabel.Text = "● Đang bật viền xanh tập trung (chuột bấm xuyên 100%)";
            _statusLabel.ForeColor = Color.FromArgb(125, 211, 252);
            _toggleButton.Text = $"TẮT VIỀN XANH{shortcutSuffix}";
            _toggleButton.BackColor = Color.FromArgb(37, 99, 235);
            _toggleButton.ForeColor = Color.White;
            _toggleButton.FlatAppearance.BorderColor = activeColor;
        }
        else
        {
            _statusLabel.Text = "○ Viền xanh đang tạm tắt — bật lại bất cứ lúc nào";
            _statusLabel.ForeColor = TextMuted;
            _toggleButton.Text = $"BẬT VIỀN XANH NGAY{shortcutSuffix}";
            _toggleButton.BackColor = Color.FromArgb(51, 65, 85);
            _toggleButton.ForeColor = TextPrimary;
            _toggleButton.FlatAppearance.BorderColor = Color.FromArgb(100, 116, 139);
        }

        for (int i = 0; i < _presetButtons.Count; i++)
        {
            bool selected = _settings.PresetIndex == i;
            StyleSwatchSelection(_presetButtons[i], selected, AppSettings.Presets[i].ToColor());
        }

        bool customSelected = _settings.PresetIndex < 0 || _settings.PresetIndex >= AppSettings.Presets.Count;
        StyleSwatchSelection(_customColorButton, customSelected, activeColor);

        if (!customSelected)
        {
            BluePreset p = AppSettings.Presets[_settings.PresetIndex];
            _presetDescLabel.Text = $"💡 {p.Name}: {p.Subtitle}";
        }
        else
        {
            _presetDescLabel.Text = $"💡 Đang dùng màu tùy chỉnh ({_settings.CustomColorHex})";
        }

        Icon newIcon = IconFactory.CreateGlowIcon(activeColor, _settings.IsEnabled);
        Icon? oldIcon = _currentIcon;
        _currentIcon = newIcon;
        Icon = newIcon;
        _trayIcon.Icon = newIcon;
        oldIcon?.Dispose();

        _previewBanner.Invalidate();
    }

    private void OnPreviewBannerPaint(object? sender, PaintEventArgs e)
    {
        Graphics g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;

        Rectangle rect = new(2, 2, _previewBanner.Width - 5, _previewBanner.Height - 5);
        using (var bgPath = IconFactory.CreateRoundedRect(rect, 8f))
        using (var bgBrush = new SolidBrush(Color.FromArgb(13, 20, 36)))
        {
            g.FillPath(bgBrush, bgPath);
        }

        if (_settings.IsEnabled)
        {
            Color c = _settings.GetActiveColor();
            int glowLayers = Math.Clamp(_settings.SpreadPixels / 16, 3, 12);
            int maxAlpha = (int)(160 * (_settings.IntensityPercent / 100f));

            for (int i = glowLayers; i >= 1; i--)
            {
                float inset = i * 1.4f;
                var layerRect = new RectangleF(
                    rect.X + inset * 0.5f,
                    rect.Y + inset * 0.5f,
                    Math.Max(8, rect.Width - inset),
                    Math.Max(8, rect.Height - inset));

                int alpha = (int)(maxAlpha * MathF.Pow(1f - (i - 1f) / glowLayers, 1.8f) * 0.38f);
                using var path = IconFactory.CreateRoundedRect(layerRect, Math.Max(3f, 8f - inset * 0.3f));
                using var pen = new Pen(Color.FromArgb(Math.Clamp(alpha, 0, 255), c), 2.5f);
                g.DrawPath(pen, path);
            }

            if (_settings.Style == GlowStyle.FocusFrame)
            {
                using var rimPath = IconFactory.CreateRoundedRect(rect, 8f);
                using var rimPen = new Pen(Color.FromArgb(Math.Clamp(maxAlpha + 40, 0, 255), c), 2.2f);
                g.DrawPath(rimPen, rimPath);
            }
        }
        else
        {
            using var offPath = IconFactory.CreateRoundedRect(rect, 8f);
            using var offPen = new Pen(Color.FromArgb(71, 85, 105), 1.2f);
            g.DrawPath(offPen, offPath);
        }

        string label = _settings.IsEnabled ? "FOCUS ON" : "OFF";
        using var font = new Font("Segoe UI Semibold", 7.8f, FontStyle.Bold);
        SizeF textSize = g.MeasureString(label, font);
        using var textBrush = new SolidBrush(_settings.IsEnabled ? Color.FromArgb(186, 230, 253) : TextMuted);
        g.DrawString(
            label,
            font,
            textBrush,
            (rect.Width - textSize.Width) * 0.5f + 2,
            (rect.Height - textSize.Height) * 0.5f + 2);
    }

    private static void CreateDesktopShortcut()
    {
        try
        {
            string? exePath = Environment.ProcessPath;
            if (string.IsNullOrWhiteSpace(exePath))
                return;

            string desktopDir = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
            string shortcutPath = Path.Combine(desktopDir, "BlueFocus - Viền Xanh Học Bài.lnk");

            Type? shellType = Type.GetTypeFromProgID("WScript.Shell");
            if (shellType is null)
                throw new InvalidOperationException("Không tìm thấy WScript.Shell trên hệ thống.");

            object? shell = Activator.CreateInstance(shellType);
            object? shortcut = shellType.InvokeMember(
                "CreateShortcut",
                BindingFlags.InvokeMethod,
                null,
                shell,
                new object[] { shortcutPath });

            if (shortcut is not null)
            {
                Type scType = shortcut.GetType();
                scType.InvokeMember("TargetPath", BindingFlags.SetProperty, null, shortcut, new object[] { exePath });
                scType.InvokeMember("WorkingDirectory", BindingFlags.SetProperty, null, shortcut, new object[] { Path.GetDirectoryName(exePath) ?? "" });
                scType.InvokeMember("Description", BindingFlags.SetProperty, null, shortcut, new object[] { "Bật viền ánh sáng xanh dịu mắt quanh màn hình để tập trung học bài" });
                scType.InvokeMember("Save", BindingFlags.InvokeMethod, null, shortcut, Array.Empty<object>());
            }

            MessageBox.Show(
                "Đã tạo lối tắt \"BlueFocus - Viền Xanh Học Bài\" ngoài màn hình Desktop!\nTừ giờ bạn có thể mở nhanh bất cứ lúc nào.",
                "Tạo lối tắt thành công",
                MessageBoxButtons.OK,
                MessageBoxIcon.Information);
        }
        catch (Exception ex)
        {
            MessageBox.Show(
                $"Không thể tạo lối tắt tự động: {ex.Message}",
                "Thông báo",
                MessageBoxButtons.OK,
                MessageBoxIcon.Warning);
        }
    }

    private static Panel CreateCardPanel()
    {
        var card = new Panel
        {
            Dock = DockStyle.Top,
            AutoSize = true,
            AutoSizeMode = AutoSizeMode.GrowAndShrink,
            BackColor = CardBg,
            Padding = new Padding(14, 10, 14, 10),
            Margin = new Padding(0, 0, 0, 9)
        };
        card.Paint += (s, e) =>
        {
            if (s is Control c)
            {
                using var pen = new Pen(CardBorder, 1f);
                e.Graphics.DrawRectangle(pen, 0, 0, c.Width - 1, c.Height - 1);
            }
        };
        return card;
    }

    private static Label CreateSectionTitle(string text)
    {
        return new Label
        {
            Text = text,
            UseMnemonic = false,
            Font = new Font("Segoe UI Semibold", 10f, FontStyle.Bold),
            ForeColor = TextPrimary,
            AutoSize = true,
            Margin = new Padding(0, 0, 0, 3)
        };
    }

    private static TableLayoutPanel CreateSliderHeader(string title, out Label valueLabel)
    {
        var row = new TableLayoutPanel
        {
            Dock = DockStyle.Top,
            AutoSize = true,
            ColumnCount = 2,
            BackColor = CardBg,
            Margin = new Padding(0, 2, 0, 0)
        };
        row.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100f));
        row.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));

        var lbl = new Label
        {
            Text = title,
            ForeColor = TextMuted,
            AutoSize = true,
            Margin = new Padding(0)
        };

        valueLabel = new Label
        {
            Text = "",
            Font = new Font("Segoe UI Semibold", 9.5f, FontStyle.Bold),
            ForeColor = Color.FromArgb(125, 211, 252),
            AutoSize = true,
            Margin = new Padding(0)
        };

        row.Controls.Add(lbl, 0, 0);
        row.Controls.Add(valueLabel, 1, 0);
        return row;
    }

    private static Button CreateColorSwatchButton(string name, Color swatchColor)
    {
        var btn = new Button
        {
            Text = "    " + name,
            AutoSize = false,
            Height = 34,
            Padding = new Padding(8, 2, 6, 2),
            Margin = new Padding(0, 0, 6, 6),
            FlatStyle = FlatStyle.Flat,
            BackColor = Color.FromArgb(15, 23, 42),
            ForeColor = TextPrimary,
            Font = new Font("Segoe UI", 8.8f, FontStyle.Regular),
            TextAlign = ContentAlignment.MiddleLeft,
            Cursor = Cursors.Hand,
            Tag = swatchColor
        };
        btn.FlatAppearance.BorderSize = 1;
        btn.FlatAppearance.BorderColor = CardBorder;
        btn.Paint += (s, e) =>
        {
            if (s is Button b && b.Tag is Color dotColor)
            {
                e.Graphics.SmoothingMode = SmoothingMode.AntiAlias;
                int y = (b.Height - 12) / 2;
                using var brush = new SolidBrush(dotColor);
                e.Graphics.FillEllipse(brush, 9, y, 12, 12);
            }
        };
        return btn;
    }

    private static void UpdateSwatchDot(Button btn, Color newColor)
    {
        btn.Tag = newColor;
        btn.Invalidate();
    }

    private static void StyleSwatchSelection(Button btn, bool selected, Color accentColor)
    {
        if (selected)
        {
            btn.BackColor = Color.FromArgb(30, 58, 95);
            btn.FlatAppearance.BorderColor = accentColor;
            btn.FlatAppearance.BorderSize = 2;
        }
        else
        {
            btn.BackColor = Color.FromArgb(15, 23, 42);
            btn.FlatAppearance.BorderColor = CardBorder;
            btn.FlatAppearance.BorderSize = 1;
        }
    }

    private static Button CreateFooterButton(string text, Color bg, Color border)
    {
        var btn = new Button
        {
            Text = text,
            AutoSize = true,
            MinimumSize = new Size(138, 36),
            Padding = new Padding(10, 4, 10, 4),
            Margin = new Padding(0, 0, 10, 6),
            FlatStyle = FlatStyle.Flat,
            BackColor = bg,
            ForeColor = TextPrimary,
            Font = new Font("Segoe UI Semibold", 9f, FontStyle.Bold),
            Cursor = Cursors.Hand
        };
        btn.FlatAppearance.BorderSize = 1;
        btn.FlatAppearance.BorderColor = border;
        return btn;
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            _trayIcon.Dispose();
            _trayMenu.Dispose();
            _currentIcon?.Dispose();
        }
        base.Dispose(disposing);
    }

    private sealed class DoubleBufferedPanel : Panel
    {
        public DoubleBufferedPanel()
        {
            DoubleBuffered = true;
            ResizeRedraw = true;
        }
    }
}
