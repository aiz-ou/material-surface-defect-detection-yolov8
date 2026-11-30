# installer.py
import os
import sys
import subprocess
import shutil
import site

def run_cmd(cmd, shell=False):
    print(">", " ".join(cmd) if isinstance(cmd, (list,tuple)) else cmd)
    return subprocess.call(cmd, shell=shell)

def create_run_bat(target_py="ui.py"):
    cwd = os.getcwd()
    bat_path = os.path.join(cwd, "run_app.bat")
    # 使用 %~dp0 可确保在 bat 中使用脚本所在目录执行
    bat_content = '@echo off\r\ncd /d "%~dp0"\r\n"%~dp0\\{}"\r\npause\r\n'.format(target_py)
    # 上面一行会尝试直接执行 ui.py as an executable; better to call python:
    # 如果想确保使用系统 python，可以改写为 python "%~dp0\ui.py"
    bat_content = '@echo off\r\ncd /d "%~dp0"\npython "%~dp0\\{}"\npause\n'.format(target_py)
    with open(bat_path, "w", encoding="utf-8") as f:
        f.write(bat_content)
    print("已生成:", bat_path)
    return bat_path

def create_shortcut_pywin(bat_path, name="材料表面力学缺陷视觉检测系统"):
    try:
        import pythoncom
        from win32com.shell import shell, shellcon
        from win32com.client import Dispatch
    except Exception as e:
        print("pywin32 not available:", e)
        return False

    desktop = os.path.join(os.path.expanduser("~"), "Desktop")
    shortcut_path = os.path.join(desktop, name + ".lnk")
    shell = Dispatch('WScript.Shell')
    shortcut = shell.CreateShortCut(shortcut_path)
    shortcut.Targetpath = bat_path
    shortcut.WorkingDirectory = os.path.dirname(bat_path)
    shortcut.WindowStyle = 1
    shortcut.IconLocation = bat_path  # optional: set icon
    shortcut.save()
    print("已在桌面创建快捷方式:", shortcut_path)
    return True

def create_shortcut_vbs(bat_path, name="材料表面力学缺陷视觉检测系统"):
    desktop = os.path.join(os.path.expanduser("~"), "Desktop")
    shortcut_path = os.path.join(desktop, name + ".lnk")
    # 使用完整路径并替换双引号
    vbs = r'''Set oWS = WScript.CreateObject("WScript.Shell")
sLinkFile = "{}"
Set oLink = oWS.CreateShortcut(sLinkFile)
oLink.TargetPath = "{}"
oLink.WorkingDirectory = "{}"
oLink.WindowStyle = 1
oLink.Save
'''.format(shortcut_path.replace('"','""'), bat_path.replace('"','""'), os.path.dirname(bat_path).replace('"','""'))
    vbs_path = os.path.join(os.getcwd(), "create_shortcut.vbs")
    with open(vbs_path, "w", encoding="utf-8") as f:
        f.write(vbs)
    try:
        # use cscript to run non-interactive
        subprocess.check_call(["cscript", "//Nologo", vbs_path])
        print("已在桌面创建快捷方式（vbs）:", shortcut_path)
        return True
    except Exception as e:
        print("使用 VBS 创建快捷方式失败:", e)
        return False
    finally:
        try:
            os.remove(vbs_path)
        except:
            pass

def ensure_virtualenv(venv_dir="venv"):
    # 如果当前是虚拟环境则跳过
    if hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("检测到已激活的虚拟环境，跳过创建虚拟环境。")
        return None
    if os.path.exists(venv_dir):
        print("虚拟环境已存在：", venv_dir)
        return os.path.abspath(venv_dir)
    print("创建虚拟环境:", venv_dir)
    run_cmd([sys.executable, "-m", "venv", venv_dir])
    return os.path.abspath(venv_dir)

def install_requirements(python_exe=None, packages=None):
    if python_exe is None:
        python_exe = sys.executable
    if packages is None:
        packages = ["streamlit", "opencv-python", "numpy", "Pillow", "torch", "torchvision"]
    print("开始安装依赖（可能需要几分钟）...")
    cmd = [python_exe, "-m", "pip", "install", "--upgrade", "pip"]
    run_cmd(cmd)
    cmd = [python_exe, "-m", "pip", "install"] + packages
    return run_cmd(cmd)

def main():
    print("材料表面力学缺陷视觉检测系统 安装器")
    print("建议以管理员身份运行以便创建桌面快捷方式（如出现权限问题请右键以管理员方式运行）")
    print()

    bat_path = create_run_bat("ui.py")

    while True:
        print("\n操作选项：")
        print("1) 创建/激活虚拟环境并安装依赖 (推荐)")
        print("2) 仅安装依赖到当前 Python")
        print("3) 创建桌面快捷方式")
        print("4) 打包为单文件 exe（需 PyInstaller，详见说明）")
        print("5) 退出")
        choice = input("请选择 (1-5): ").strip()
        if choice == "1":
            venv_dir = ensure_virtualenv("venv")
            if venv_dir:
                # 选择虚拟环境中的 python
                python_exe = os.path.join(venv_dir, "Scripts", "python.exe")
                if not os.path.exists(python_exe):
                    python_exe = sys.executable
                install_requirements(python_exe)
                print("虚拟环境依赖安装完成。激活方法：在 cmd 中运行:", os.path.join(venv_dir, "Scripts", "activate.bat"))
        elif choice == "2":
            install_requirements(sys.executable)
        elif choice == "3":
            # 优先使用 pywin32 创建快捷方式
            ok = create_shortcut_pywin(bat_path)
            if not ok:
                create_shortcut_vbs(bat_path)
        elif choice == "4":
            print("开始打包（需先 pip install pyinstaller）")
            print("建议命令：pyinstaller --onefile --noconsole --add-data \"models\\best.pt;models\" ui.py")
            print("更多细节见帮助文档。")
        elif choice == "5":
            break
        else:
            print("无效选择")

    input("按回车键退出...")

if __name__ == "__main__":
    main()
