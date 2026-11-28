; Inno Setup 6 installer script for Nullis
; Build with: iscc /DMyAppVersion=0.1.0 packaging\windows\nullis.iss

#ifndef MyAppVersion
  #define MyAppVersion "0.1.0"
#endif

#define MyAppName "Nullis"
#define MyAppPublisher "Siddhant Rattu"
#define MyAppURL "https://github.com/SiddhantRattu/Nullis"
#define MyAppExeName "Nullis.exe"

[Setup]
AppId={{8E9B3D16-4B7A-4F8B-A1E2-31D4F0F7A109}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
DefaultDirName={localappdata}\Programs\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
PrivilegesRequired=lowest
LicenseFile=..\..\LICENSE
SetupIconFile=nullis.ico
OutputDir=..\..\dist
OutputBaseFilename=Nullis-Setup-{#MyAppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\{#MyAppExeName}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &Desktop shortcut"; GroupDescription: "Additional shortcuts:"
Name: "autostart"; Description: "Start Nullis automatically on Windows login"; GroupDescription: "Windows Integration:"; Flags: unchecked
Name: "contextmenu"; Description: "Add 'Add to Nullis' to Windows Explorer right-click menu"; GroupDescription: "Windows Integration:"

[Files]
Source: "..\..\dist\pyinstaller\Nullis\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\NOTICE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\README.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Parameters: "desktop"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Parameters: "desktop"; Tasks: desktopicon

[Registry]
; Optional HKCU Login Autostart
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "Nullis"; ValueData: """{app}\{#MyAppExeName}"" desktop"; Flags: uninsdeletevalue; Tasks: autostart

; Optional HKCU Explorer Context Menu (Directories + Supported Document Extensions)
Root: HKCU; Subkey: "Software\Classes\Directory\shell\Nullis"; ValueType: string; ValueName: ""; ValueData: "Add to Nullis"; Flags: uninsdeletekey; Tasks: contextmenu
Root: HKCU; Subkey: "Software\Classes\Directory\shell\Nullis\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" quick-add ""%1"""; Flags: uninsdeletekey; Tasks: contextmenu

Root: HKCU; Subkey: "Software\Classes\SystemFileAssociations\.pdf\shell\Nullis"; ValueType: string; ValueName: ""; ValueData: "Add to Nullis"; Flags: uninsdeletekey; Tasks: contextmenu
Root: HKCU; Subkey: "Software\Classes\SystemFileAssociations\.pdf\shell\Nullis\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" quick-add ""%1"""; Flags: uninsdeletekey; Tasks: contextmenu

Root: HKCU; Subkey: "Software\Classes\SystemFileAssociations\.docx\shell\Nullis"; ValueType: string; ValueName: ""; ValueData: "Add to Nullis"; Flags: uninsdeletekey; Tasks: contextmenu
Root: HKCU; Subkey: "Software\Classes\SystemFileAssociations\.docx\shell\Nullis\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExeName}"" quick-add ""%1"""; Flags: uninsdeletekey; Tasks: contextmenu

[Run]
Filename: "{app}\{#MyAppExeName}"; Parameters: "desktop"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent
