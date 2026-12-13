using System.Diagnostics;
using System.Drawing;
using Microsoft.Win32;

namespace BlueFocusGlow;

public sealed class GlowOverlayManager : IDisposable
{
    private readonly List<GlowOverlayForm> _overlays = new();
    private readonly System.Windows.Forms.Timer _animTimer;
    private readonly Stopwatch _breathClock = Stopwatch.StartNew();

    private AppSettings _settings;
    private float _fadeProgress; // 0.0 (off) -> 1.0 (on)
    private bool _disposed;

    public GlowOverlayManager(AppSettings settings)
    {
        _settings = settings;
        _fadeProgress = settings.IsEnabled ? 0f : 0f;

        _animTimer = new System.Windows.Forms.Timer
        {
            Interval = 33 // ~30 FPS only while fading or breathing
        };
        _animTimer.Tick += OnAnimationTick;

        SystemEvents.DisplaySettingsChanged += OnDisplaySettingsChanged;

        SyncMonitors();
        ApplySettings(settings, immediate: false);
    }

    public void ApplySettings(AppSettings settings, bool immediate = false)
    {
        _settings = settings;
        SyncMonitors();

        foreach (var overlay in _overlays)
        {
            overlay.ApplyExcludeFromCapture(_settings.ExcludeFromCapture);
        }

        if (immediate)
        {
            _fadeProgress = _settings.IsEnabled ? 1f : 0f;
            PushCurrentFrame();
            UpdateTimerState();
        }
        else
        {
            if (_settings.IsEnabled)
            {
                EnsureOverlaysVisible();
            }

            PushCurrentFrame();
            UpdateTimerState();
        }
    }

    private void SyncMonitors()
    {
        Screen[] targetScreens;
        if (_settings.AllMonitors)
        {
            targetScreens = Screen.AllScreens;
        }
        else
        {
            Screen primary = Screen.PrimaryScreen ?? Screen.AllScreens.First();
            targetScreens = new[] { primary };
        }

        while (_overlays.Count > targetScreens.Length)
        {
            int last = _overlays.Count - 1;
            _overlays[last].Close();
            _overlays[last].Dispose();
            _overlays.RemoveAt(last);
        }

        for (int i = 0; i < targetScreens.Length; i++)
        {
            Rectangle bounds = targetScreens[i].Bounds;
            if (i < _overlays.Count)
            {
                _overlays[i].UpdateScreenBounds(bounds);
            }
            else
            {
                var form = new GlowOverlayForm(bounds);
                form.Show();
                form.ApplyExcludeFromCapture(_settings.ExcludeFromCapture);
                _overlays.Add(form);
            }
        }
    }

    private void EnsureOverlaysVisible()
    {
        foreach (var overlay in _overlays)
        {
            if (!overlay.Visible)
            {
                overlay.Show();
            }
            overlay.EnsureTopMost();
        }
    }

    private void OnAnimationTick(object? sender, EventArgs e)
    {
        const float fadeStep = 0.14f; // ~230ms smooth transition
        float target = _settings.IsEnabled ? 1f : 0f;

        if (MathF.Abs(_fadeProgress - target) > 0.005f)
        {
            if (_fadeProgress < target)
                _fadeProgress = MathF.Min(target, _fadeProgress + fadeStep);
            else
                _fadeProgress = MathF.Max(target, _fadeProgress - fadeStep);
        }
        else
        {
            _fadeProgress = target;
        }

        PushCurrentFrame();

        if (_fadeProgress <= 0.001f && !_settings.IsEnabled)
        {
            foreach (var overlay in _overlays)
            {
                if (overlay.Visible)
                {
                    overlay.Hide();
                }
            }
        }

        UpdateTimerState();
    }

    private void PushCurrentFrame()
    {
        float breathMultiplier = 1f;
        if (_settings.BreathingEnabled && _settings.IsEnabled)
        {
            // Calm 8-second sinusoidal breathing cycle between 68% and 100% of chosen intensity
            double seconds = _breathClock.Elapsed.TotalSeconds;
            float wave = (MathF.Sin((float)(seconds * (2.0 * Math.PI / 8.0))) + 1f) * 0.5f;
            breathMultiplier = 0.68f + 0.32f * wave;
        }

        float normalizedIntensity = Math.Clamp(_settings.IntensityPercent / 100f, 0.05f, 1f);
        // Smoothstep on fade progress so toggle ON/OFF feels natural
        float smoothFade = _fadeProgress * _fadeProgress * (3f - 2f * _fadeProgress);
        byte masterAlpha = (byte)Math.Clamp(
            (int)MathF.Round(255f * normalizedIntensity * smoothFade * breathMultiplier),
            0,
            255);

        Color activeColor = _settings.GetActiveColor();

        foreach (var overlay in _overlays)
        {
            if (masterAlpha > 0 && !overlay.Visible)
            {
                overlay.Show();
                overlay.ApplyExcludeFromCapture(_settings.ExcludeFromCapture);
                overlay.EnsureTopMost();
            }

            overlay.RenderGlow(activeColor, _settings.SpreadPixels, _settings.Style, masterAlpha);
        }
    }

    private void UpdateTimerState()
    {
        float target = _settings.IsEnabled ? 1f : 0f;
        bool fading = MathF.Abs(_fadeProgress - target) > 0.005f;
        bool breathing = _settings.IsEnabled && _settings.BreathingEnabled;

        if (fading || breathing)
        {
            if (!_animTimer.Enabled)
                _animTimer.Start();
        }
        else
        {
            if (_animTimer.Enabled)
                _animTimer.Stop();
        }
    }

    private void OnDisplaySettingsChanged(object? sender, EventArgs e)
    {
        if (_disposed)
            return;

        SyncMonitors();
        PushCurrentFrame();
    }

    public void Dispose()
    {
        if (_disposed)
            return;

        _disposed = true;
        SystemEvents.DisplaySettingsChanged -= OnDisplaySettingsChanged;
        _animTimer.Stop();
        _animTimer.Dispose();

        foreach (var overlay in _overlays)
        {
            overlay.Close();
            overlay.Dispose();
        }
        _overlays.Clear();
    }
}
