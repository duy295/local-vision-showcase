using System.Threading;

namespace BlueFocusGlow;

internal static class Program
{
    private const string MutexName = @"Local\BlueFocusGlow_SingleInstance_Mutex";
    private const string ShowEventName = @"Local\BlueFocusGlow_ShowWindow_Event";

    [STAThread]
    private static int Main(string[] args)
    {
        bool smokeTest = args.Any(a => string.Equals(a, "--smoke-test", StringComparison.OrdinalIgnoreCase));
        int previewIdx = Array.FindIndex(args, a => string.Equals(a, "--dump-preview", StringComparison.OrdinalIgnoreCase));
        string? previewPath = (previewIdx >= 0 && previewIdx + 1 < args.Length) ? args[previewIdx + 1] : null;

        ApplicationConfiguration.Initialize();

        if (smokeTest || !string.IsNullOrWhiteSpace(previewPath))
        {
            return RunSmokeTest(previewPath);
        }

        using var mutex = new Mutex(true, MutexName, out bool createdNew);
        using var showEvent = new EventWaitHandle(false, EventResetMode.AutoReset, ShowEventName);

        if (!createdNew)
        {
            // Wake up existing instance so the user sees the control panel immediately
            showEvent.Set();
            return 0;
        }

        AppSettings settings = AppSettings.Load();
        using var overlayManager = new GlowOverlayManager(settings);
        using var mainForm = new MainForm(settings, overlayManager);

        // Background listener to restore window if user launches the .exe a second time
        ThreadPool.RegisterWaitForSingleObject(
            showEvent,
            (_, _) =>
            {
                if (!mainForm.IsDisposed && mainForm.IsHandleCreated)
                {
                    mainForm.BeginInvoke(mainForm.RestoreFromTray);
                }
            },
            null,
            -1,
            executeOnlyOnce: false);

        Application.Run(mainForm);
        return 0;
    }

    private static int RunSmokeTest(string? previewPath)
    {
        var testSettings = new AppSettings
        {
            IsEnabled = true,
            PresetIndex = 0,
            IntensityPercent = 60,
            SpreadPixels = 95,
            Style = GlowStyle.AmbientSoft
        };

        using var manager = new GlowOverlayManager(testSettings);
        using var form = new MainForm(testSettings, manager, smokeTestMode: true);

        var timer = new System.Windows.Forms.Timer { Interval = 180 };
        int step = 0;
        timer.Tick += (_, _) =>
        {
            step++;
            if (step == 1)
            {
                if (!string.IsNullOrWhiteSpace(previewPath))
                {
                    Directory.CreateDirectory(Path.GetDirectoryName(previewPath)!);
                    using var bmp = new Bitmap(form.Width, form.Height);
                    form.DrawToBitmap(bmp, new Rectangle(0, 0, form.Width, form.Height));
                    bmp.Save(previewPath, System.Drawing.Imaging.ImageFormat.Png);
                }

                // Verify switching style to FocusFrame renders cleanly
                testSettings.Style = GlowStyle.FocusFrame;
                manager.ApplySettings(testSettings, immediate: true);
            }
            else
            {
                timer.Stop();
                timer.Dispose();
                form.ExitApplication();
            }
        };

        form.Shown += (_, _) => timer.Start();
        Application.Run(form);
        Console.WriteLine($"SMOKE_TEST_OK DPI={form.DeviceDpi} SIZE={form.Width}x{form.Height}");
        return 0;
    }
}
