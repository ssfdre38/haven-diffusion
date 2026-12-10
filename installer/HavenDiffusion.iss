; Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
; SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial
;
; Haven Diffusion Windows Installer (Inno Setup 6.6+ / 7.x)
; Build via CI or locally:
;   iscc /DAppVersion=0.7.0 /DStageDir=path\to\staged /DOutDir=path\to\out installer\HavenDiffusion.iss

#ifndef AppVersion
  #define AppVersion "0.7.0"
#endif
#ifndef StageDir
  #define StageDir "..\dist\win-x64"
#endif
#ifndef OutDir
  #define OutDir "..\dist"
#endif

[Setup]
AppId={{C6B42D18-9F53-4E81-A72E-5D91B3C4E801}
AppName=Haven Diffusion
AppVersion={#AppVersion}
AppVerName=Haven Diffusion {#AppVersion}
AppPublisher=Barrer Software (Grey Liquid Labs)
AppPublisherURL=https://grey-liquid.com/haven-diffusion.html
AppSupportURL=https://github.com/ssfdre38/haven-diffusion/issues
AppUpdatesURL=https://github.com/ssfdre38/haven-diffusion/releases
VersionInfoCompany=Barrer Software (Grey Liquid Labs)
VersionInfoDescription=Haven Diffusion Setup - Clean-Room ISO C++20 Diffusion Engine & Studio
VersionInfoCopyright=Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
VersionInfoProductName=Haven Diffusion
VersionInfoProductTextVersion={#AppVersion}
VersionInfoVersion={#AppVersion}.0
DefaultDirName={autopf}\Haven Diffusion
DefaultGroupName=Haven Diffusion
AllowNoIcons=yes
DisableWelcomePage=no
LicenseFile=INSTALLER_LICENSE.txt
OutputDir={#OutDir}
OutputBaseFilename=HavenDiffusion-Setup-v{#AppVersion}-win-x64
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern dark
WizardImageFile=wizard-banner.png
WizardSmallImageFile=wizard-small.png
WizardImageBackColor=#0B0D14
WizardImageStretch=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ChangesEnvironment=yes
SetupIconFile=..\assets\haven-diffusion.ico
UninstallDisplayIcon={app}\haven-diffusion.ico

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Messages]
BeveledLabel=Grey Liquid Labs | Barrer Software (grey-liquid.com)
WelcomeLabel1=Welcome to [name] Setup
WelcomeLabel2=This will install [name/ver] by Barrer Software (Grey Liquid Labs) on your computer.%n%nHaven Diffusion is a zero-dependency clean-room ISO C++20 diffusion inference engine and embedded Obsidian+Ember Studio supporting SD 1.5, SDXL, Flux.1 + T5-XXL, DiffusionForge HavenBundles, live Multi-LoRA, and OpenAI HTTP/SSE serving.%n%nNo Python or external runtime is required. Images you generate and models you load are always 100% yours.
LicenseLabel=Haven Diffusion is multi-licensed under 3 licenses: GNU AGPLv3, Commercial, and Resell Commercial.
LicenseLabel3=Please read the Haven Diffusion Multi-License Agreement below (GNU AGPLv3, Commercial, and Resell Commercial Licenses). You must accept the terms before continuing.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "addtopath"; Description: "Add haven-diff-server and haven-diff-cli to PATH"; GroupDescription: "System Integration:"

[Files]
Source: "{#StageDir}\haven-diff-server.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\haven-diff-cli.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\*.dll"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "{#StageDir}\haven-diffusion.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\NOTICE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\COMMERCIAL_LICENSE.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\RESELL_COMMERCIAL_LICENSE.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\Haven Diffusion Studio"; Filename: "{app}\haven-diff-server.exe"; Parameters: "--open"; IconFilename: "{app}\haven-diffusion.ico"; Comment: "Launch Haven Diffusion Studio (Embedded WebUI + OpenAI HTTP/SSE Server)"
Name: "{group}\Haven Diffusion Models Folder"; Filename: "{%USERPROFILE}\HavenDiffusion\models"; Comment: "Drop SD1.5, SDXL, Flux.1, or DiffusionForge .safetensors/.gguf models here"
Name: "{group}\Uninstall Haven Diffusion"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Haven Diffusion Studio"; Filename: "{app}\haven-diff-server.exe"; Parameters: "--open"; IconFilename: "{app}\haven-diffusion.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\haven-diff-server.exe"; Parameters: "--open"; Description: "Launch Haven Diffusion Studio now"; Flags: nowait postinstall skipifsilent

[Code]
var
  ServerPage: TInputQueryWizardPage;

function JsonEscape(const S: string): string;
begin
  Result := S;
  StringChangeEx(Result, '\', '\\', True);
  StringChangeEx(Result, '"', '\"', True);
  StringChangeEx(Result, #13, '\r', True);
  StringChangeEx(Result, #10, '\n', True);
  StringChangeEx(Result, #9, '\t', True);
end;

procedure InitializeWizard;
begin
  ServerPage := CreateInputQueryPage(
    wpSelectTasks,
    'Studio Network & Models Folder Settings',
    'Optional: customize bind IP/port or point to an existing models folder.',
    'Keep defaults (127.0.0.1:1234 and your user HavenDiffusion\models folder) for instant plug-and-play setup. You can also point directly to an existing checkpoints folder.');
  ServerPage.Add('Bind IP Address (127.0.0.1 for local, or LAN/VPN IP):', False);
  ServerPage.Add('TCP Port (1-65535, default 1234):', False);
  ServerPage.Add('Models Folder (leave default or paste existing folder):', False);
  ServerPage.Values[0] := '127.0.0.1';
  ServerPage.Values[1] := '1234';
  ServerPage.Values[2] := ExpandConstant('{%USERPROFILE}\HavenDiffusion\models');
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  PortText: string;
  BindPort: Integer;
begin
  Result := True;
  if CurPageID = ServerPage.ID then
  begin
    PortText := Trim(ServerPage.Values[1]);
    BindPort := StrToIntDef(PortText, -1);
    if (BindPort < 1) or (BindPort > 65535) then
    begin
      MsgBox('Please enter a valid TCP port between 1 and 65535 (default: 1234).', mbError, MB_OK);
      Result := False;
      Exit;
    end;
  end;
end;

procedure WriteServerConfig;
var
  ConfigDir, ConfigPath, BindHost, ModelsDir, DefaultModels, LorasDir, GalleryDir, JsonText: string;
  BindPort: Integer;
  Customized: Boolean;
begin
  BindHost := Trim(ServerPage.Values[0]);
  if BindHost = '' then BindHost := '127.0.0.1';
  BindPort := StrToIntDef(Trim(ServerPage.Values[1]), 1234);
  if (BindPort < 1) or (BindPort > 65535) then BindPort := 1234;
  DefaultModels := ExpandConstant('{%USERPROFILE}\HavenDiffusion\models');
  ModelsDir := Trim(ServerPage.Values[2]);
  if ModelsDir = '' then ModelsDir := DefaultModels;
  LorasDir := ExpandConstant('{%USERPROFILE}\HavenDiffusion\loras');
  GalleryDir := ExpandConstant('{%USERPROFILE}\HavenDiffusion\gallery');

  ForceDirectories(ModelsDir);
  ForceDirectories(LorasDir);
  ForceDirectories(GalleryDir);

  ConfigDir := ExpandConstant('{localappdata}\HavenDiffusion');
  ConfigPath := ConfigDir + '\server.json';
  Customized := (BindHost <> '127.0.0.1') or (BindPort <> 1234) or (CompareText(ModelsDir, DefaultModels) <> 0);

  // Preserve an existing custom server.json on default-click upgrades
  if FileExists(ConfigPath) and (not Customized) then
    Exit;

  ForceDirectories(ConfigDir);
  JsonText := '{' + #13#10 +
    '  "host": "' + JsonEscape(BindHost) + '",' + #13#10 +
    '  "port": ' + IntToStr(BindPort) + ',' + #13#10 +
    '  "models_dir": "' + JsonEscape(ModelsDir) + '",' + #13#10 +
    '  "loras_dir": "' + JsonEscape(LorasDir) + '",' + #13#10 +
    '  "gallery_dir": "' + JsonEscape(GalleryDir) + '"' + #13#10 +
    '}' + #13#10;
  SaveStringToFile(ConfigPath, JsonText, False);
end;

procedure EnvAddPath(PathToAdd: string);
var
  RootKey: Integer;
  SubKey, Paths: string;
begin
  if IsAdminInstallMode then
  begin
    RootKey := HKEY_LOCAL_MACHINE;
    SubKey := 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment';
  end
  else
  begin
    RootKey := HKEY_CURRENT_USER;
    SubKey := 'Environment';
  end;

  if not RegQueryStringValue(RootKey, SubKey, 'Path', Paths) then Paths := '';
  if Pos(';' + Uppercase(PathToAdd) + ';', ';' + Uppercase(Paths) + ';') > 0 then Exit;
  if (Length(Paths) > 0) and (Paths[Length(Paths)] <> ';') then Paths := Paths + ';';
  Paths := Paths + PathToAdd;
  RegWriteExpandStringValue(RootKey, SubKey, 'Path', Paths);
end;

procedure EnvRemovePath(PathToRemove: string);
var
  RootKey: Integer;
  SubKey, Paths, UpperPath, UpperTarget: string;
  P: Integer;
begin
  if IsAdminInstallMode then
  begin
    RootKey := HKEY_LOCAL_MACHINE;
    SubKey := 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment';
  end
  else
  begin
    RootKey := HKEY_CURRENT_USER;
    SubKey := 'Environment';
  end;

  if not RegQueryStringValue(RootKey, SubKey, 'Path', Paths) then Exit;
  UpperPath := ';' + Uppercase(Paths) + ';';
  UpperTarget := ';' + Uppercase(PathToRemove) + ';';
  P := Pos(UpperTarget, UpperPath);
  if P = 0 then Exit;
  Delete(Paths, P, Length(PathToRemove) + 1);
  if (Length(Paths) > 0) and (Paths[Length(Paths)] = ';') then Delete(Paths, Length(Paths), 1);
  if (Length(Paths) > 0) and (Paths[1] = ';') then Delete(Paths, 1, 1);
  RegWriteExpandStringValue(RootKey, SubKey, 'Path', Paths);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
  begin
    WriteServerConfig;
    if WizardIsTaskSelected('addtopath') then
      EnvAddPath(ExpandConstant('{app}'));
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
    EnvRemovePath(ExpandConstant('{app}'));
end;
