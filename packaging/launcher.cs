using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Text.RegularExpressions;
using System.Windows.Forms;

[assembly: AssemblyTitle("CallTranslator")]
[assembly: AssemblyDescription("CallTranslator Portable Launcher")]
[assembly: AssemblyProduct("CallTranslator")]
[assembly: AssemblyVersion("0.4.9.0")]
[assembly: AssemblyFileVersion("0.4.9.0")]

namespace CallTranslatorLauncher
{
    internal static class Program
    {
        private static string QuoteArg(string arg)
        {
            if (string.IsNullOrEmpty(arg))
            {
                return "\"\"";
            }
            bool needsQuotes = false;
            foreach (char c in arg)
            {
                if (char.IsWhiteSpace(c) || c == '"')
                {
                    needsQuotes = true;
                    break;
                }
            }
            if (!needsQuotes)
            {
                return arg;
            }
            var sb = new StringBuilder();
            sb.Append('"');
            int backslashes = 0;
            foreach (char c in arg)
            {
                if (c == '\\')
                {
                    backslashes++;
                }
                else if (c == '"')
                {
                    sb.Append('\\', backslashes * 2 + 1);
                    sb.Append('"');
                    backslashes = 0;
                }
                else
                {
                    if (backslashes > 0)
                    {
                        sb.Append('\\', backslashes);
                        backslashes = 0;
                    }
                    sb.Append(c);
                }
            }
            if (backslashes > 0)
            {
                sb.Append('\\', backslashes * 2);
            }
            sb.Append('"');
            return sb.ToString();
        }

        private static string JoinArgs(string[] args)
        {
            if (args == null || args.Length == 0)
            {
                return string.Empty;
            }
            var parts = new string[args.Length];
            for (int i = 0; i < args.Length; i++)
            {
                parts[i] = QuoteArg(args[i]);
            }
            return string.Join(" ", parts);
        }

        private static bool IsPendingStatusSwapped(string pendingJsonPath)
        {
            try
            {
                if (!File.Exists(pendingJsonPath))
                {
                    return false;
                }
                string raw = File.ReadAllText(pendingJsonPath, Encoding.UTF8);
                return Regex.IsMatch(raw, "\"status\"\\s*:\\s*\"swapped\"", RegexOptions.IgnoreCase);
            }
            catch
            {
                return false;
            }
        }

        private static int RunHidden(string fileName, string arguments, string workingDir, string portableRoot, int timeoutMs)
        {
            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = fileName,
                    Arguments = arguments,
                    WorkingDirectory = workingDir,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    WindowStyle = ProcessWindowStyle.Hidden,
                };
                psi.EnvironmentVariables["CALL_TRANSLATOR_PORTABLE_ROOT"] = portableRoot;
                psi.EnvironmentVariables["CALL_TRANSLATOR_STRICT_PORTABLE"] = "1";

                using (Process proc = Process.Start(psi))
                {
                    if (proc == null)
                    {
                        return -1;
                    }
                    if (!proc.WaitForExit(timeoutMs))
                    {
                        try { proc.Kill(); } catch { }
                        return -2;
                    }
                    return proc.ExitCode;
                }
            }
            catch
            {
                return -1;
            }
        }

        private static void RunApplyUpdateScript(string applyPs1, string portableRoot, bool rollback)
        {
            string args = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "
                + QuoteArg(applyPs1)
                + " -PortableRoot "
                + QuoteArg(portableRoot)
                + (rollback ? " -Rollback" : string.Empty);
            RunHidden("powershell.exe", args, portableRoot, portableRoot, 60000);
        }

        [STAThread]
        private static int Main(string[] args)
        {
            string exePath = Assembly.GetExecutingAssembly().Location;
            string portableRoot = Path.GetDirectoryName(exePath) ?? AppDomain.CurrentDomain.BaseDirectory;
            portableRoot = portableRoot.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);

            string appDir = Path.Combine(portableRoot, "app");
            string appExe = Path.Combine(appDir, "CallTranslator.exe");
            string appNext = Path.Combine(portableRoot, "app_next");
            string appBak = Path.Combine(portableRoot, "app_bak");
            string pendingJson = Path.Combine(portableRoot, "data", "update_pending.json");
            string applyPs1 = Path.Combine(portableRoot, "cache", "update", "apply_update.ps1");

            // 1. Apply staged hot-update swap or pending recovery before launching app\CallTranslator.exe
            if (File.Exists(applyPs1))
            {
                if (Directory.Exists(appNext) || (Directory.Exists(appBak) && File.Exists(pendingJson)))
                {
                    RunApplyUpdateScript(applyPs1, portableRoot, false);
                }
            }

            // 2. If update was just swapped, run silent --verify-startup and auto-rollback on failure
            if (Directory.Exists(appBak) && IsPendingStatusSwapped(pendingJson) && File.Exists(appExe))
            {
                int verifyRc = RunHidden(appExe, "--verify-startup", appDir, portableRoot, 30000);
                if (verifyRc != 0 && File.Exists(applyPs1))
                {
                    RunApplyUpdateScript(applyPs1, portableRoot, true);
                }
            }

            if (!File.Exists(appExe))
            {
                if (args == null || args.Length == 0)
                {
                    MessageBox.Show(
                        "未找到主程序文件：\n" + appExe + "\n\n请确认完整解压便携包后再启动 CallTranslator.exe。",
                        "通话翻译助手",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                }
                return 1;
            }

            // 3. Launch app\CallTranslator.exe with strict portable environment
            bool hasCliArgs = args != null && args.Length > 0;
            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = appExe,
                    Arguments = JoinArgs(args),
                    WorkingDirectory = appDir,
                    UseShellExecute = false,
                    CreateNoWindow = hasCliArgs,
                };
                psi.EnvironmentVariables["CALL_TRANSLATOR_PORTABLE_ROOT"] = portableRoot;
                psi.EnvironmentVariables["CALL_TRANSLATOR_STRICT_PORTABLE"] = "1";

                Process child = Process.Start(psi);
                if (child == null)
                {
                    return 1;
                }
                if (hasCliArgs)
                {
                    child.WaitForExit();
                    return child.ExitCode;
                }
                return 0;
            }
            catch (Exception ex)
            {
                if (!hasCliArgs)
                {
                    MessageBox.Show(
                        "启动主程序失败：\n" + ex.Message,
                        "通话翻译助手",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                }
                return 1;
            }
        }
    }
}
