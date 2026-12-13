using System.Drawing;

namespace BlueFocusGlow;

public sealed class GlowOverlayForm : Form
{
    private static readonly float[] Bayer4x4 =
    {
        -0.46875f,  0.03125f, -0.34375f,  0.15625f,
         0.28125f, -0.21875f,  0.40625f, -0.09375f,
        -0.28125f,  0.21875f, -0.40625f,  0.09375f,
         0.46875f, -0.03125f,  0.34375f, -0.15625f
    };

    private Rectangle _targetBounds;
    private IntPtr _hDib = IntPtr.Zero;
    private int _dibWidth;
    private int _dibHeight;

    private Color _renderedColor = Color.Empty;
    private int _renderedSpread = -1;
    private GlowStyle _renderedStyle = (GlowStyle)(-1);
    private byte _currentAlpha = 0;

    public GlowOverlayForm(Rectangle screenBounds)
    {
        _targetBounds = screenBounds;

        FormBorderStyle = FormBorderStyle.None;
        StartPosition = FormStartPosition.Manual;
        ShowInTaskbar = false;
        TopMost = true;
        Bounds = screenBounds;
        Text = "BlueFocus Overlay";
    }

    protected override bool ShowWithoutActivation => true;

    protected override CreateParams CreateParams
    {
        get
        {
            CreateParams cp = base.CreateParams;
            cp.ExStyle |= NativeMethods.WS_EX_LAYERED
                        | NativeMethods.WS_EX_TRANSPARENT
                        | NativeMethods.WS_EX_TOPMOST
                        | NativeMethods.WS_EX_TOOLWINDOW
                        | NativeMethods.WS_EX_NOACTIVATE;
            return cp;
        }
    }

    public void UpdateScreenBounds(Rectangle newBounds)
    {
        if (_targetBounds != newBounds)
        {
            _targetBounds = newBounds;
            Bounds = newBounds;
            InvalidateDibCache();
        }
    }

    public void ApplyExcludeFromCapture(bool exclude)
    {
        if (!IsHandleCreated)
            return;

        try
        {
            NativeMethods.SetWindowDisplayAffinity(
                Handle,
                exclude ? NativeMethods.WDA_EXCLUDEFROMCAPTURE : NativeMethods.WDA_NONE);
        }
        catch
        {
            // Ignore on older Windows versions that do not support WDA_EXCLUDEFROMCAPTURE
        }
    }

    public void EnsureTopMost()
    {
        if (!IsHandleCreated || !Visible)
            return;

        NativeMethods.SetWindowPos(
            Handle,
            NativeMethods.HWND_TOPMOST,
            _targetBounds.X,
            _targetBounds.Y,
            _targetBounds.Width,
            _targetBounds.Height,
            NativeMethods.SWP_NOACTIVATE | NativeMethods.SWP_SHOWWINDOW);
    }

    public void RenderGlow(Color color, int baseSpreadPx, GlowStyle style, byte masterAlpha)
    {
        if (!IsHandleCreated)
        {
            CreateControl();
        }

        int width = Math.Max(64, _targetBounds.Width);
        int height = Math.Max(64, _targetBounds.Height);

        // Scale spread thickness cleanly with screen resolution relative to 1080p baseline
        float scale = Math.Clamp(Math.Min(width, height) / 1080f, 0.75f, 2.5f);
        int effectiveSpread = Math.Clamp((int)MathF.Round(baseSpreadPx * scale), 16, Math.Min(width, height) / 2 - 4);

        bool needsRebuild = _hDib == IntPtr.Zero
                         || _dibWidth != width
                         || _dibHeight != height
                         || _renderedColor.ToArgb() != color.ToArgb()
                         || _renderedSpread != effectiveSpread
                         || _renderedStyle != style;

        if (needsRebuild)
        {
            RebuildDib(width, height, color, effectiveSpread, style, scale);
            _renderedColor = color;
            _renderedSpread = effectiveSpread;
            _renderedStyle = style;
        }

        if (needsRebuild || _currentAlpha != masterAlpha)
        {
            _currentAlpha = masterAlpha;
            PushLayeredWindow(masterAlpha);
        }
    }

    private void InvalidateDibCache()
    {
        if (_hDib != IntPtr.Zero)
        {
            NativeMethods.DeleteObject(_hDib);
            _hDib = IntPtr.Zero;
        }
    }

    private unsafe void RebuildDib(int width, int height, Color color, int spread, GlowStyle style, float scale)
    {
        InvalidateDibCache();

        var bmi = new NativeMethods.BITMAPINFO
        {
            bmiHeader = new NativeMethods.BITMAPINFOHEADER
            {
                biSize = (uint)sizeof(NativeMethods.BITMAPINFOHEADER),
                biWidth = width,
                biHeight = -height, // Top-down DIB
                biPlanes = 1,
                biBitCount = 32,
                biCompression = 0
            }
        };

        IntPtr hDib = NativeMethods.CreateDIBSection(
            IntPtr.Zero,
            ref bmi,
            NativeMethods.DIB_RGB_COLORS,
            out IntPtr pBits,
            IntPtr.Zero,
            0);

        if (hDib == IntPtr.Zero || pBits == IntPtr.Zero)
            return;

        _hDib = hDib;
        _dibWidth = width;
        _dibHeight = height;

        uint* pixels = (uint*)pBits;

        if (style == GlowStyle.AmbientSoft)
        {
            RenderAmbientSoft(pixels, width, height, color, spread);
        }
        else
        {
            RenderFocusFrame(pixels, width, height, color, spread, scale);
        }
    }

    private static unsafe void RenderAmbientSoft(uint* pixels, int width, int height, Color color, int spread)
    {
        const float peakEdgeOpacity = 225f; // Soft comfort maximum at physical screen bezel

        float[] fx = new float[width];
        float[] fy = new float[height];

        float invS = 1f / spread;

        for (int x = 0; x < width; x++)
        {
            int dist = Math.Min(x, width - 1 - x);
            if (dist < spread)
            {
                float t = 1f - dist * invS;
                fx[x] = MathF.Pow(t, 2.05f);
            }
        }

        for (int y = 0; y < height; y++)
        {
            int dist = Math.Min(y, height - 1 - y);
            if (dist < spread)
            {
                float t = 1f - dist * invS;
                fy[y] = MathF.Pow(t, 2.05f);
            }
        }

        uint r = color.R;
        uint g = color.G;
        uint b = color.B;

        // Top and bottom strips (full width)
        for (int y = 0; y < spread; y++)
        {
            FillAmbientRow(pixels + y * width, width, y, fy[y], fx, r, g, b, peakEdgeOpacity);
        }

        for (int y = Math.Max(spread, height - spread); y < height; y++)
        {
            FillAmbientRow(pixels + y * width, width, y, fy[y], fx, r, g, b, peakEdgeOpacity);
        }

        // Middle rows: only left and right border strips need computation (center remains 0x00000000)
        int midStart = spread;
        int midEnd = height - spread;
        int rightStart = Math.Max(spread, width - spread);

        for (int y = midStart; y < midEnd; y++)
        {
            uint* row = pixels + y * width;
            int bayerRow = (y & 3) << 2;

            for (int x = 0; x < spread; x++)
            {
                row[x] = PackPremultipliedPixel(fx[x] * peakEdgeOpacity + Bayer4x4[bayerRow | (x & 3)], r, g, b);
            }

            for (int x = rightStart; x < width; x++)
            {
                row[x] = PackPremultipliedPixel(fx[x] * peakEdgeOpacity + Bayer4x4[bayerRow | (x & 3)], r, g, b);
            }
        }
    }

    private static unsafe void FillAmbientRow(
        uint* row,
        int width,
        int y,
        float fyVal,
        float[] fx,
        uint r,
        uint g,
        uint b,
        float peakEdgeOpacity)
    {
        int bayerRow = (y & 3) << 2;
        for (int x = 0; x < width; x++)
        {
            float fxVal = fx[x];
            // Screen blend avoids sharp 45-degree corner miter lines
            float combined = fxVal + fyVal - fxVal * fyVal;
            float alpha255 = combined * peakEdgeOpacity + Bayer4x4[bayerRow | (x & 3)];
            row[x] = PackPremultipliedPixel(alpha255, r, g, b);
        }
    }

    private static unsafe void RenderFocusFrame(
        uint* pixels,
        int width,
        int height,
        Color color,
        int spread,
        float scale)
    {
        const float peakOpacity = 238f;
        float cornerRadius = MathF.Round(22f * scale);
        float rimThickness = MathF.Max(3.5f, 5.5f * scale);
        int margin = Math.Min(Math.Min(width, height) / 2, (int)MathF.Ceiling(MathF.Max(spread, cornerRadius + spread * 0.5f)));

        float hx = width * 0.5f;
        float hy = height * 0.5f;
        float innerHx = hx - cornerRadius;
        float innerHy = hy - cornerRadius;
        float invSpread = 1f / spread;

        uint r = color.R;
        uint g = color.G;
        uint b = color.B;

        for (int y = 0; y < height; y++)
        {
            bool inTopOrBottom = y < margin || y >= height - margin;
            uint* row = pixels + y * width;
            float py = MathF.Abs(y + 0.5f - hy);
            float qy = py - innerHy;
            int bayerRow = (y & 3) << 2;

            if (inTopOrBottom)
            {
                for (int x = 0; x < width; x++)
                {
                    row[x] = ComputeFramePixel(x, hx, innerHx, qy, cornerRadius, rimThickness, spread, invSpread, bayerRow, r, g, b, peakOpacity);
                }
            }
            else
            {
                for (int x = 0; x < margin; x++)
                {
                    row[x] = ComputeFramePixel(x, hx, innerHx, qy, cornerRadius, rimThickness, spread, invSpread, bayerRow, r, g, b, peakOpacity);
                }

                int rightStart = Math.Max(margin, width - margin);
                for (int x = rightStart; x < width; x++)
                {
                    row[x] = ComputeFramePixel(x, hx, innerHx, qy, cornerRadius, rimThickness, spread, invSpread, bayerRow, r, g, b, peakOpacity);
                }
            }
        }
    }

    private static uint ComputeFramePixel(
        int x,
        float hx,
        float innerHx,
        float qy,
        float cornerRadius,
        float rimThickness,
        int spread,
        float invSpread,
        int bayerRow,
        uint r,
        uint g,
        uint b,
        float peakOpacity)
    {
        float px = MathF.Abs(x + 0.5f - hx);
        float qx = px - innerHx;

        float ox = MathF.Max(qx, 0f);
        float oy = MathF.Max(qy, 0f);
        float outsideDist = MathF.Sqrt(ox * ox + oy * oy);
        float insideDist = MathF.Min(MathF.Max(qx, qy), 0f);

        // Signed distance to rounded screen boundary (negative inside screen, >0 in physical corner tip)
        float sdf = outsideDist + insideDist - cornerRadius;
        float inwardDist = sdf >= 0f ? 0f : -sdf;

        if (inwardDist >= spread)
            return 0;

        float rim = inwardDist <= rimThickness
            ? 0.92f
            : 0.92f * MathF.Exp(-(inwardDist - rimThickness) / (rimThickness * 1.15f));

        float t = 1f - inwardDist * invSpread;
        float halo = MathF.Pow(t, 2.35f) * 0.56f;

        float combined = MathF.Min(1f, rim + halo * (1f - rim * 0.65f));
        float alpha255 = combined * peakOpacity + Bayer4x4[bayerRow | (x & 3)];
        return PackPremultipliedPixel(alpha255, r, g, b);
    }

    private static uint PackPremultipliedPixel(float alpha255, uint r, uint g, uint b)
    {
        if (alpha255 <= 0.5f)
            return 0;

        uint a = alpha255 >= 255f ? 255u : (uint)(alpha255 + 0.5f);
        uint pr = (r * a + 127u) / 255u;
        uint pg = (g * a + 127u) / 255u;
        uint pb = (b * a + 127u) / 255u;

        return (a << 24) | (pr << 16) | (pg << 8) | pb;
    }

    private void PushLayeredWindow(byte masterAlpha)
    {
        if (_hDib == IntPtr.Zero || !IsHandleCreated)
            return;

        IntPtr screenDc = NativeMethods.GetDC(IntPtr.Zero);
        IntPtr memDc = NativeMethods.CreateCompatibleDC(screenDc);
        IntPtr oldObj = IntPtr.Zero;

        try
        {
            oldObj = NativeMethods.SelectObject(memDc, _hDib);

            var dstPoint = new NativeMethods.POINT(_targetBounds.X, _targetBounds.Y);
            var size = new NativeMethods.SIZE(_dibWidth, _dibHeight);
            var srcPoint = new NativeMethods.POINT(0, 0);
            var blend = new NativeMethods.BLENDFUNCTION
            {
                BlendOp = NativeMethods.AC_SRC_OVER,
                BlendFlags = 0,
                SourceConstantAlpha = masterAlpha,
                AlphaFormat = NativeMethods.AC_SRC_ALPHA
            };

            NativeMethods.UpdateLayeredWindow(
                Handle,
                screenDc,
                ref dstPoint,
                ref size,
                memDc,
                ref srcPoint,
                0,
                ref blend,
                NativeMethods.ULW_ALPHA);
        }
        finally
        {
            if (oldObj != IntPtr.Zero)
                NativeMethods.SelectObject(memDc, oldObj);
            if (memDc != IntPtr.Zero)
                NativeMethods.DeleteDC(memDc);
            if (screenDc != IntPtr.Zero)
                NativeMethods.ReleaseDC(IntPtr.Zero, screenDc);
        }
    }

    protected override void Dispose(bool disposing)
    {
        InvalidateDibCache();
        base.Dispose(disposing);
    }
}
