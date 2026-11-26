; Inno Setup script for Jarvis
; Compile: iscc installer/setup.iss

#define MyAppName "Jarvis Data Analyst"
#define MyAppVersion "3.3.0"
#define MyAppPublisher "Alex Njenga"
#define MyAppURL "https://github.com/yourusername/jarvis"
#define MyAppExeName "jarvis.exe"

[Setup]
AppId={{A1B2C3D4-E5F6-7890-ABCD-EF1234567890}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={autopf}\{#MyAppName}
DisableProgramGroupPage=yes
LicenseFile=installer/LICENSE.txt
OutputDir=installer/output
OutputBaseFilename=jarvis_setup_{#MyAppVersion}
SetupIconFile=installer/jarvis.ico
Compression=lzma
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=admin
ArchitecturesInstall=64
ArchitecturesAllowed=x64

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "quicklaunchicon"; Description: "{cm:CreateQuickLaunchIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked; OnlyBelowVersion: 0,6.1

[Files]
Source: "installer/output/jarvis.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "installer/ollama-windows-installer.exe"; DestDir: "{tmp}"; Flags: ignoreversion; Components: ollama
Source: "installer/pull_model.bat"; DestDir: "{app}"; Flags: ignoreversion; Components: ollama
Source: "jarvis_tests\data\*.csv"; DestDir: "{app}\jarvis_tests\data"; Flags: ignoreversion external; Components: sampledata
Source: "README.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{commondesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon
Name: "{userappdata}\Microsoft\Internet Explorer\Quick Launch\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Tasks: quicklaunchicon

[Run]
; Install Ollama if not present
Filename: "{tmp}\ollama-windows-installer.exe"; Parameters: "/S"; StatusMsg: "Installing Ollama..."; Flags: waituntilterminated runhidden; Components: ollama; Check: not OllamaInstalled

; Pull the default model after Ollama install
Filename: "{app}\pull_model.bat"; StatusMsg: "Downloading AI model (qwen2.5-coder:3b)..."; Flags: waituntilterminated runhidden; Components: ollama; Check: OllamaInstalled

[Code]
function OllamaInstalled: Boolean;
begin
  Result := FileExists(ExpandConstant('{localappdata}\Programs\Ollama\ollama.exe')) or
            FileExists(ExpandConstant('{pf}\Ollama\ollama.exe')) or
            Exec('cmd.exe', '/c where ollama', '', SW_HIDE, ewNoWait, 0);
end;

function InitializeSetup(): Boolean;
begin
  // Check for admin rights
  if not IsAdminLoggedOn() then begin
    MsgBox('This installer requires administrator privileges. Please run as administrator.', mbError, MB_OK);
    Result := False;
  end else begin
    Result := True;
  end;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if CurPageID = wpReady then begin
    // Check system requirements
    if not CheckSystemRequirements() then begin
      if MsgBox('Your system may not meet the minimum requirements.'#13#10 +
                'RAM: 4 GB minimum (8 GB recommended)'#13#10 +
                'Disk: 2 GB free space'#13#10 +
                'Continue anyway?', mbConfirmation, MB_YESNO) = IDNO then begin
        Result := False;
      end;
    end;
  end;
end;

function CheckSystemRequirements(): Boolean;
var
  RamMB: Int64;
  DiskFreeMB: Int64;
begin
  Result := True;
  // Check RAM (minimum 4 GB)
  if not GetSystemMemoryInfo(RamMB) then begin
    Result := False;
  end else if RamMB < 4096 then begin
    Result := False;
  end;

  // Check disk space (minimum 2 GB free on install drive)
  if not GetDiskFreeSpace(ExpandConstant('{sd}\'), DiskFreeMB) then begin
    Result := False;
  end else if DiskFreeMB < 2048 then begin
    Result := False;
  end;
end;

function GetSystemMemoryInfo(var TotalMB: Int64): Boolean;
var
  MemStatus: TMemoryStatus;
begin
  MemStatus.dwLength := SizeOf(MemStatus);
  GlobalMemoryStatus(MemStatus);
  TotalMB := MemStatus.ullTotalPhys div (1024 * 1024);
  Result := True;
end;

function GetDiskFreeSpace(Drive: String; var FreeMB: Int64): Boolean;
var
  FreeBytes, TotalBytes: Int64;
begin
  if GetDiskFreeSpaceEx(Drive, FreeBytes, TotalBytes, nil) then begin
    FreeMB := FreeBytes div (1024 * 1024);
    Result := True;
  end else begin
    Result := False;
  end;
end;

procedure RedesignWizardForm;
begin
  // Customize the wizard form if needed
end;