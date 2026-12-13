using System.Drawing;
using System.Drawing.Drawing2D;

namespace BlueFocusGlow;

internal static class IconFactory
{
    public static Icon CreateGlowIcon(Color accentColor, bool isActive)
    {
        using var bmp = new Bitmap(64, 64);
        using (Graphics g = Graphics.FromImage(bmp))
        {
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.Clear(Color.Transparent);

            Color baseFill = Color.FromArgb(245, 16, 24, 40);
            using (var bgPath = CreateRoundedRect(new RectangleF(4, 4, 56, 56), 15f))
            using (var bgBrush = new SolidBrush(baseFill))
            {
                g.FillPath(bgBrush, bgPath);
            }

            Color borderCol = isActive
                ? accentColor
                : Color.FromArgb(140, 100, 116, 139);

            if (isActive)
            {
                using var outerGlowPath = CreateRoundedRect(new RectangleF(6, 6, 52, 52), 13f);
                using var outerPen = new Pen(Color.FromArgb(95, accentColor), 8f);
                g.DrawPath(outerPen, outerGlowPath);
            }

            using (var rimPath = CreateRoundedRect(new RectangleF(7, 7, 50, 50), 12f))
            using (var rimPen = new Pen(borderCol, 4.2f))
            {
                g.DrawPath(rimPen, rimPath);
            }

            // Center focus dot
            Color dotColor = isActive
                ? Color.FromArgb(245, Math.Min(255, accentColor.R + 40), Math.Min(255, accentColor.G + 40), 255)
                : Color.FromArgb(140, 148, 163, 184);
            using (var dotBrush = new SolidBrush(dotColor))
            {
                g.FillEllipse(dotBrush, 24, 24, 16, 16);
            }
        }

        IntPtr hIcon = bmp.GetHicon();
        try
        {
            using Icon temp = Icon.FromHandle(hIcon);
            return (Icon)temp.Clone();
        }
        finally
        {
            NativeMethods.DestroyIcon(hIcon);
        }
    }

    public static GraphicsPath CreateRoundedRect(RectangleF rect, float radius)
    {
        float d = radius * 2f;
        var path = new GraphicsPath();
        path.AddArc(rect.X, rect.Y, d, d, 180, 90);
        path.AddArc(rect.Right - d, rect.Y, d, d, 270, 90);
        path.AddArc(rect.Right - d, rect.Bottom - d, d, d, 0, 90);
        path.AddArc(rect.X, rect.Bottom - d, d, d, 90, 90);
        path.CloseFigure();
        return path;
    }
}
