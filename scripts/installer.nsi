; SenseVoice Personal Studio - NSIS installer script
; Compile via scripts\build_installer.ps1 (preferred) or:
;   makensis /DAPP_VERSION=1.0.0 /DSOURCE_DIR=dist\SenseVoiceStudio ^
;            /DOUT_FILE=dist\SenseVoiceStudio-Setup-1.0.0.exe scripts\installer.nsi

Unicode true

!ifndef APP_NAME
  !define APP_NAME "SenseVoice Personal Studio"
!endif
!ifndef APP_VERSION
  !define APP_VERSION "1.0.0"
!endif
!ifndef APP_PUBLISHER
  !define APP_PUBLISHER "SenseVoice"
!endif
!ifndef APP_ID
  !define APP_ID "SenseVoiceStudio"
!endif
!ifndef SOURCE_DIR
  !error "SOURCE_DIR must be defined (path to assembled dist folder)"
!endif
!ifndef OUT_FILE
  !error "OUT_FILE must be defined (path to output setup exe)"
!endif

!ifndef APP_ICON
  !define APP_ICON ""
!endif

Name "${APP_NAME}"
OutFile "${OUT_FILE}"
InstallDir "$LOCALAPPDATA\Programs\SenseVoiceStudio"
InstallDirRegKey HKCU "Software\${APP_ID}" "InstallDir"
RequestExecutionLevel user
ShowInstDetails show
ShowUnInstDetails show
SetCompressor /SOLID lzma

!include "MUI2.nsh"

!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN
!define MUI_FINISHPAGE_RUN_FUNCTION "LaunchApp"
!define MUI_FINISHPAGE_RUN_TEXT "运行 ${APP_NAME}"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "SimpChinese"

Function .onInit
  ; Default user data directory (kept outside the install folder so uninstall
  ; never removes personal recordings, datasets or exported models).
  CreateDirectory "$DOCUMENTS\SenseVoiceStudio"
FunctionEnd

Function LaunchApp
  CreateDirectory "$DOCUMENTS\SenseVoiceStudio"
  Exec '"$INSTDIR\sensevoice-studio.exe" --project-dir "$DOCUMENTS\SenseVoiceStudio\project"'
FunctionEnd

Section "Install" SecInstall
  SetOutPath "$INSTDIR"

  ; Package the assembled release folder (exe + python_worker + README + optional runtime).
  File /r "${SOURCE_DIR}\*.*"

  WriteUninstaller "$INSTDIR\uninstall.exe"

  CreateDirectory "$DOCUMENTS\SenseVoiceStudio"

  ; Start Menu shortcut
  CreateDirectory "$SMPROGRAMS\${APP_NAME}"
  CreateShortcut "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk" \
    "$INSTDIR\sensevoice-studio.exe" \
    "--project-dir $\"$DOCUMENTS\SenseVoiceStudio\project$\"" \
    "$INSTDIR\sensevoice-studio.exe" 0
  CreateShortcut "$SMPROGRAMS\${APP_NAME}\Uninstall ${APP_NAME}.lnk" \
    "$INSTDIR\uninstall.exe"

  ; Desktop shortcut
  CreateShortcut "$DESKTOP\${APP_NAME}.lnk" \
    "$INSTDIR\sensevoice-studio.exe" \
    "--project-dir $\"$DOCUMENTS\SenseVoiceStudio\project$\"" \
    "$INSTDIR\sensevoice-studio.exe" 0

  ; Uninstall registry entries (per-user installation, no admin required)
  WriteRegStr HKCU "Software\${APP_ID}" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_ID}" "DisplayName" "${APP_NAME}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_ID}" "DisplayVersion" "${APP_VERSION}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_ID}" "Publisher" "${APP_PUBLISHER}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_ID}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_ID}" "DisplayIcon" "$INSTDIR\sensevoice-studio.exe"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_ID}" "UninstallString" "$\"$INSTDIR\uninstall.exe$\""
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_ID}" "QuietUninstallString" "$\"$INSTDIR\uninstall.exe$\" /S"
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_ID}" "NoModify" 1
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_ID}" "NoRepair" 1

  DetailPrint "Installation complete: $INSTDIR"
  DetailPrint "Project data directory: $DOCUMENTS\SenseVoiceStudio\project"
SectionEnd

Section "Uninstall"
  Delete "$DESKTOP\${APP_NAME}.lnk"
  Delete "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk"
  Delete "$SMPROGRAMS\${APP_NAME}\Uninstall ${APP_NAME}.lnk"
  RMDir "$SMPROGRAMS\${APP_NAME}"

  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_ID}"
  DeleteRegKey HKCU "Software\${APP_ID}"

  ; Remove program files only; user data under Documents\SenseVoiceStudio is kept.
  RMDir /r "$INSTDIR"
SectionEnd
