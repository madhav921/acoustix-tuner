; Inno Setup script for Acoustix Tuner.
; Built by scripts/build_exe.py, which passes AppVersion, SourceDir and OutputDir.
; Installs for the current user only, so no administrator password is needed.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{6B0D7A43-5A71-4F57-9C47-0F2C2B8E1A9D}
AppName=Acoustix Tuner
AppVersion={#AppVersion}
AppPublisher=Madhav
DefaultDirName={localappdata}\Programs\Acoustix Tuner
DefaultGroupName=Acoustix Tuner
DisableProgramGroupPage=yes
DisableDirPage=yes
DisableReadyPage=yes
PrivilegesRequired=lowest
OutputDir={#OutputDir}
OutputBaseFilename=AcoustixTuner-Setup-{#AppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\AcoustixTuner.exe

[Tasks]
Name: "desktopicon"; Description: "Put a Class Video Maker icon on the desktop"; Flags: checkedonce

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\Class Video Maker"; Filename: "{app}\AcoustixTuner.exe"
Name: "{autodesktop}\Class Video Maker"; Filename: "{app}\AcoustixTuner.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\AcoustixTuner.exe"; Description: "Open Class Video Maker now"; Flags: nowait postinstall skipifsilent
