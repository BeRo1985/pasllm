program pasllmmusic;
{$ifndef fpc}
 {$apptype console}
{$endif}
{$i PasLLM.inc}

uses {$ifdef unix}cthreads,{$endif}
     {$ifdef windows}Windows,{$endif}
     SysUtils,Classes,Math,PasLLM.Types,PasLLM.Music,PasLLM.Music.Score,PasLLM.Music.MIDI,
     PasLLM.Audio.Codec,PasLLMMusicIO,
     PasLLM.Arch.ACEMusic.LM,PasLLM.Arch.ACEMusic.DiT,PasLLM.Music.Flash,PasLLM.Music.Flash.Inputs;

// The command line owns file names separately from the model request.
type TPasLLMMusicOptions=record
      Request:TPasLLMMusicRequest;
      Settings:TPasLLMMusicSettings;
      OutputFile:string;
      LatentFile:string;
      PlanFile:string;
      ABCFile:string;
      StateFile:string;
      PCMFile:string;
      InputsFile:string;
      InputsOnly:boolean;
      Encode:TPasLLMAudioEncodeOptions;
     end;

     // The console sink tracks elapsed time and writes optional live audio and checkpoints.
     { TPasLLMConsoleProgress }
     TPasLLMConsoleProgress=class
      private
       fStarted:TPasLLMUInt64;
       fLastReport:TPasLLMUInt64;
       fModel:TPasLLMMusicModel;
       fStream:TFileStream;
       fStateFile:string;
      public
       constructor Create(const aModel:TPasLLMMusicModel);
       destructor Destroy; override;
       procedure Stream(const aStart:TPasLLMSizeInt;const aStereo:TPasLLMFloatDynamicArray);
       procedure Save(const aState:TPasLLMFlashState);
       procedure Report(const aStage:TPasLLMMusicStage;const aCompleted,aTotal:TPasLLMInt32;const aMessage:string);
     end;

{ TPasLLMConsoleProgress }

// Progress formatting depends on the selected model.
constructor TPasLLMConsoleProgress.Create(const aModel:TPasLLMMusicModel);
begin

 inherited Create;

 fModel:=aModel;
 fStarted:=TThread.GetTickCount64;

end;

// The streaming file is owned by the console sink.
destructor TPasLLMConsoleProgress.Destroy;
begin
 FreeAndNil(fStream);
 inherited Destroy;
end;

// Each packet is written as contiguous interleaved stereo floats.
procedure TPasLLMConsoleProgress.Stream(const aStart:TPasLLMSizeInt;const aStereo:TPasLLMFloatDynamicArray);
var PCM:TPasLLMFloatDynamicArray;
    Index,Frames:TPasLLMInt32;
begin
 Frames:=length(aStereo) div 2;
 SetLength(PCM,Frames*2);
 for Index:=0 to Frames-1 do begin
  PCM[Index*2]:=aStereo[Index];
  PCM[(Index*2)+1]:=aStereo[Index+Frames];
 end;
 if (fStream.Position<>aStart*8) or (Frames=0) then begin
  raise EStreamError.Create('Discontinuous Flash audio packet');
 end;
 fStream.WriteBuffer(PCM[0],length(PCM)*4);
end;

// Checkpoint replacement occurs only after the complete payload reaches the temporary file.
procedure TPasLLMConsoleProgress.Save(const aState:TPasLLMFlashState);
var Output:TFileStream;
    Identifier:TGUID;
    Temporary:string;
    Replaced:boolean;
begin
 if length(aState.Codes)>0 then begin
  // Keep the preceding checkpoint intact until the new one has been closed.
  if CreateGUID(Identifier)<>0 then begin
   raise EStreamError.Create('Cannot allocate a Flash checkpoint file name');
  end;
  Temporary:=fStateFile+'.'+GUIDToString(Identifier)+'.tmp';
  Output:=TFileStream.Create(Temporary,fmCreate);
  try
   try
    PasLLMSaveFlash(Output,aState);
   finally
    FreeAndNil(Output);
   end;
   {$ifdef windows}
   Replaced:=MoveFileExW(PWideChar(UnicodeString(Temporary)),PWideChar(UnicodeString(fStateFile)),
                         MOVEFILE_REPLACE_EXISTING or MOVEFILE_WRITE_THROUGH);
   {$else}
   Replaced:=RenameFile(Temporary,fStateFile);
   {$endif}
   if not Replaced then begin
    raise EStreamError.Create('Cannot replace Flash checkpoint '+fStateFile);
   end;
  except
   SysUtils.DeleteFile(Temporary);
   raise;
  end;
 end;
end;

// The console limits recurring status messages while retaining stage boundaries.
procedure TPasLLMConsoleProgress.Report(const aStage:TPasLLMMusicStage;const aCompleted,aTotal:TPasLLMInt32;const aMessage:string);
var NowTicks:TPasLLMUInt64;
begin

 NowTicks:=TThread.GetTickCount64;
 if aMessage<>'' then begin
  fStarted:=NowTicks;
  fLastReport:=NowTicks;
  writeln(ErrOutput,aMessage);
 end else if aTotal>0 then begin
  case aStage of
   TPasLLMMusicStage.Score,TPasLLMMusicStage.Tokens:begin
    if ((aCompleted=1) or ((aCompleted mod 25)=0)) or (aCompleted=aTotal) then begin
     writeln(ErrOutput,'Tokens ',aCompleted,'/',aTotal,' (',(TThread.GetTickCount64-fStarted) div 1000,' s elapsed)');
    end;
   end;
   TPasLLMMusicStage.Diffusion:begin
    writeln(ErrOutput,'Diffusion ',aCompleted,'/',aTotal,' (',(TThread.GetTickCount64-fStarted) div 1000,' s elapsed)');
   end;
   TPasLLMMusicStage.LoadingWeights,TPasLLMMusicStage.Prompt,TPasLLMMusicStage.AudioFrames:begin
    if ((aCompleted=1) or (aCompleted=aTotal)) or ((NowTicks-fLastReport)>=2000) then begin
     case aStage of
      TPasLLMMusicStage.LoadingWeights:begin
       if fModel=TPasLLMMusicModel.MiniMaxMusic3 then begin
        write(ErrOutput,'Model layers loaded ');
       end else begin
        write(ErrOutput,'Backbone layers loaded ');
       end;
      end;
      TPasLLMMusicStage.Prompt:begin
       if fModel=TPasLLMMusicModel.MiniMaxMusic3 then begin
        write(ErrOutput,'Prompt token-layers ');
       end else begin
        write(ErrOutput,'Prompt layers ');
       end;
      end;
      else begin
       write(ErrOutput,'Audio frames ');
      end;
     end;
     writeln(ErrOutput,aCompleted,'/',aTotal,' (',(NowTicks-fStarted) div 1000,' s elapsed)');
     fLastReport:=NowTicks;
    end;
   end;
   TPasLLMMusicStage.Decoding:begin
    if fModel in [TPasLLMMusicModel.HeartMuLa,TPasLLMMusicModel.MuLaCover,TPasLLMMusicModel.MiniMaxMusic3,
                  TPasLLMMusicModel.StableAudio3SmallMusic] then begin
     writeln(ErrOutput,'Stereo decoder ',aCompleted,'/',aTotal);
    end else begin
     writeln(ErrOutput,'Decoder tile ',aCompleted,'/',aTotal);
    end;
   end;
   else begin
   end;
  end;
 end;

 Flush(ErrOutput);

end;

// The help lists model-specific controls alongside common output options.
procedure Help;
begin
 writeln('pasllmmusic --prompt="music description" --output=song.wav [options]');
 writeln('  --output=FILE       .wav, .aif/.aiff, .flac, .mp3, .ogg (Vorbis) or .opus by the extension');
 writeln('  --bits=16|24|32     Sample bits of WAV, AIFF and FLAC output (default 16)');
 writeln('  --quality=N         MP3 and Opus bit rate in kbit/s (default 192 and 128), Vorbis quality -1..10 (default 6)');
 writeln('  --checkpoints=DIR   ACE-Step checkpoints or parent of YuE2-3B and YuE2-Vae (default: local HF cache for YuE2)');
{writeln('  --model=NAME        turbo (default), xl-base, xl-sft, yue2, heartmula, mulacover, minimax-music3 or stable-audio-3');}
 writeln('  --model=NAME        turbo (default), xl-turbo, xl-base, xl-sft, yue2, heartmula, mulacover, minimax-music3 or stable-audio-3');
 writeln('  HeartMuLa models use --checkpoints=DIR or HEARTMULA_CHECKPOINTS (default ckpt)');
 writeln('  --model=ace-music-v1-flash    ACE Music https://acemusic.ai (ACEMUSIC_CHECKPOINTS or --checkpoints=DIR)');
 writeln('  --plan-file=FILE    Read a complete or partial Flash plan. --plan-out=FILE writes the resolved plan');
 writeln('  --inputs-in=FILE --inputs-out=FILE   Read or save Flash generation inputs JSON. CLI options take priority');
 writeln('  --lm-precision=bf16|int4|int8|fp8|mxfp8   Select the local Flash checkpoint (default bf16)');
 writeln('  --draft-tokens=0..8   Verify DSpark music proposals with the target LM (default 0)');
 writeln('  --lora=FILE --lora-scale=N   Local Flash LM adapter, positive scale up to 2 (default 1)');
 writeln('  --device-layers=1..24   Number of LM layers on Vulkan. Omit for all layers');
 writeln('  --score-semitones=-12..12 --score-octaves=-2..2  Transpose the whole score and shift the vocal line');
 writeln('  --score-tokens=1..8192   Cap generated ABC at a complete bar (default 8192 tokens)');
 writeln('  --source=FILE --sheetsage=DIR   Transcribe a cover with SheetSage2 and MERT-v2-FullSong (CC BY-NC 4.0)');
 writeln('  --transcribe-only=yes --abc-out=FILE   Save only the score, with no Flash weights required');
 writeln('  --plan-caption=TEXT --plan-caption-prompt=yes --max-duration=N');
 writeln('  --plan-only=yes     Stop after writing --plan-out. --score-only=yes stops after writing --abc-out');
 writeln('  --plan=full         Write an ABC score before the music. --abc-file=FILE supplies a score for a cover');
 writeln('  --keyscale=KEY --time-signature=N --language=CODE --bpm=N   Override plan fields');
 writeln('  --loop-depth=1..3 --solver=midpoint|euler|ab3 --redo=12|16|32 --duration=1..600 --minimum-duration=N');
 writeln('  --whole-song=yes --fixed-window=yes --staged=yes --stream-pcm=FILE (48 kHz interleaved stereo float32)');
 writeln('  --state-out=FILE --resume=FILE --retake=SECONDS --render-codes=yes');
 writeln('  --pause-after=SECONDS   Stop after saving this many seconds of music codes to --state-out');
 writeln('  --music-temperature=N --music-top-k=N --music-top-p=N --music-penalty=N --music-window=N');
 writeln('                      The same sampling options accept --plan- and --score- in place of --music-');
 writeln('  MiniMax Music 3 uses --checkpoints=DIR or MINIMAX_MUSIC3_CHECKPOINTS (default MiniMax-Music3)');
 writeln('  Stable Audio 3 uses --checkpoints=DIR or STABLE_AUDIO3_CHECKPOINTS (default Stable-Audio-3/small-music-base)');
 writeln('  --melody-midi=FILE  Required MuLaCover melody in MIDI format 0 or 1');
 writeln('  --chord-midi=FILE   MuLaCover chord notes in MIDI format 0 or 1 (optional)');
 writeln('  --drum-midi=FILE    MuLaCover drum notes in MIDI format 0 or 1 (optional)');
 writeln('  --latents=FILE.npy  Decode saved YuE2 latents using local YuE2-Vae weights');
 writeln('  --plan=MODE         YuE2 score: off (default), melody, or full with chords');
 writeln('  --abc-file=FILE     Provide a UTF-8 ABC score for YuE2 (implies full unless melody is selected)');
{writeln('  --steps=N           Diffusion steps: turbo 1..20 (8), xl-base/yue2 1..200 (32), xl-sft 1..200 (50)');}
 writeln('  --steps=N           Diffusion steps: turbo and xl-turbo 1..20 (8), xl-base/yue2 1..200 (32), xl-sft 1..200 (50)');
 writeln('                      MiniMax Music 3 uses 30 diffusion steps per window by default');
 writeln('                      Stable Audio 3 Small Music Base uses 1..200 Euler steps (default 50)');
 writeln('  --duration=N        ACE-Step length in seconds, 1..600 (default: 5-Hz LM prediction, 120 s without LM)');
 writeln('                      MiniMax Music 3 stops at song end, up to 300 s by default');
 writeln('                      Stable Audio 3 takes a fixed instrumental length of 1..120 seconds (default 120)');
 writeln('                      YuE2 maximum, 1..360 seconds (default: generate until music end, up to 360 s)');
 writeln('                      HeartMuLa and MuLaCover stop at song end, up to 120 and 300 s by default');
 writeln('                      HeartCodec uses 10 diffusion steps by default; override with --steps=N');
 writeln('  --minimum-duration=N  YuE2 music does not end before N seconds, 1..360 and at most --duration');
 writeln('                      (default: the model''s own 8 s); equal to --duration, the song lasts exactly that long');
 writeln('  --seed=N            Repeatable noise seed (default generated at startup)');
 writeln('  --backend=cpu|vulkan  Inference backend (PASLLM_BACKEND or cpu)');
 {$if defined(darwin) or defined(macos)}
 writeln('  --backend=metal       Metal for ACE Music v1 Flash');
 {$ifend}
 writeln('  --lyrics=TEXT       Lyrics, including optional section tags (default instrumental)');
 writeln('  --lyrics-file=FILE  Read UTF-8 lyrics from a file instead');
 writeln('  --cfg-scale=N       Guidance scale, minimum 1 (HeartMuLa 3.0, MuLaCover 1.5, Stable Audio 3 Small Music Base 7.0)');
 writeln('  --language=CODE     ACE-Step vocal language (default en). For other models use --prompt.');
 writeln('  --bpm=N             ACE-Step tempo. For other models describe the tempo in --prompt.');
 writeln('  ACE-Step only, audio files in any supported format, resampled to 48 kHz:');
 writeln('  --source=FILE       Source song of a task; it sets the length of the song');
 writeln('  --timbre=FILE       Timbre reference');
 writeln('  --task=NAME         text (default), repaint, cover, lego, extract or complete (the last four need --source)');
 writeln('  --repaint-start=S   Start of the range of repaint and lego in seconds (default 0)');
 writeln('  --repaint-end=S     End of that range in seconds (default: end of the source)');
 writeln('  --seam=MODE         How a repainted range meets the source: balanced (default), conservative or aggressive');
 writeln('  --cover-strength=N  Share of the cover steps that follow the source, 0..1 (default: all)');
 writeln('  --cover-noise-strength=N  How close to the source a cover starts, 0..1 (default 0, pure noise)');
 writeln('  --track=NAME        Instrument of lego and extract; repeat for the instruments of complete');
end;

// Read the song lyrics from the supplied text or file.
function ReadLyrics(const aFile:string):TPasLLMUTF8String;
var Stream:TFileStream;
begin

 Stream:=TFileStream.Create(aFile,fmOpenRead or fmShareDenyWrite);

 try
  SetLength(result,Stream.Size);

  if length(result)>0 then begin
   Stream.ReadBuffer(result[1],length(result));
  end;
 finally
  FreeAndNil(Stream);
 end;

 // Strip a UTF-8 byte order mark and normalize lyrics from text editors.
 if (((length(result)>=3) and (ord(result[1])=$ef)) and (ord(result[2])=$bb)) and (ord(result[3])=$bf) then begin
  Delete(result,1,3);
 end;

 result:=TPasLLMUTF8String(StringReplace(string(result),#13#10,#10,[rfReplaceAll]));

end;

// Plan, score and portable inputs are written as UTF-8 without an extra header.
procedure WriteTextFile(const aName:string;const aText:TPasLLMUTF8String);
var Output:TFileStream;
begin
 if aName<>'' then begin
  Output:=TFileStream.Create(aName,fmCreate);
  try
   if length(aText)>0 then begin
    Output.WriteBuffer(aText[1],length(aText));
   end;
   writeln(aName);
  finally
   FreeAndNil(Output);
  end;
 end;
end;

// Flash-specific options share the same request record as the public API.
function FlashOption(const aName,aValue:string;var aOptions:TPasLLMMusicOptions):boolean;
var Stage:TPasLLMFlashStage;
    Field:string;
    Sampling:TPasLLMFlashSampling;
    Position:TPasLLMDouble;

 // Boolean options accept only the two documented spellings.
 function Enabled:boolean;
 begin
  if (aValue<>'yes') and (aValue<>'no') then begin
   raise EArgumentException.Create('Expected --'+aName+'=yes or no');
  end;
  result:=aValue='yes';
 end;

begin

 // File names and model settings are independent of the selected sampling stage.
 result:=true;
 if aName='plan-out' then begin
  aOptions.PlanFile:=aValue;
 end else if aName='lora' then begin
  aOptions.Request.Adapter:=aValue;
 end else if aName='lora-scale' then begin
  aOptions.Request.AdapterScale:=StrToFloat(aValue,TFormatSettings.Invariant);
  if not (aOptions.Request.AdapterScale>0.0) then begin
   raise EArgumentException.Create('Expected a positive Flash LoRA scale');
  end;
 end else if aName='lm-precision' then begin
  if aValue='bf16' then begin
   aOptions.Request.LanguageModel:='lm';
  end else begin
   aOptions.Request.LanguageModel:='lm-'+aValue;
  end;
 end else if aName='abc-out' then begin
  aOptions.ABCFile:=aValue;
 end else if aName='state-out' then begin
  aOptions.StateFile:=aValue;
 end else if aName='stream-pcm' then begin
  aOptions.PCMFile:=aValue;
 end else if aName='plan-only' then begin
  aOptions.Request.Flash.PlanOnly:=Enabled;
 end else if aName='score-only' then begin
  aOptions.Request.Flash.ScoreOnly:=Enabled;
 end else if aName='whole-song' then begin
  aOptions.Request.Flash.WholeSong:=Enabled;
 end else if aName='fixed-window' then begin
  aOptions.Request.Flash.FixedWindow:=Enabled;
 end else if aName='staged' then begin
  aOptions.Request.Flash.Staged:=Enabled;
 end else if aName='render-codes' then begin
  aOptions.Request.Flash.RenderCodes:=Enabled;
 end else if aName='keyscale' then begin
  aOptions.Request.KeyScale:=TPasLLMUTF8String(aValue);
 end else if aName='time-signature' then begin
  aOptions.Request.TimeSignature:=StrToInt(aValue);
 end else if aName='loop-depth' then begin
  aOptions.Request.Flash.Depth:=StrToInt(aValue);
 end else if aName='draft-tokens' then begin
  aOptions.Request.Flash.DraftTokens:=StrToInt(aValue);
 end else if aName='device-layers' then begin
  aOptions.Request.Flash.DeviceLayers:=StrToInt(aValue);
 end else if aName='max-duration' then begin
  aOptions.Request.Flash.MaxSeconds:=StrToFloat(aValue,TFormatSettings.Invariant);
  if not (aOptions.Request.Flash.MaxSeconds>=0.08) then begin
   raise EArgumentException.Create('Expected --max-duration=0.08..600 seconds');
  end;
 end else if aName='pause-after' then begin
  Position:=StrToFloat(aValue,TFormatSettings.Invariant);
  if (not (Position>=0.04)) or (not (Position<=600)) then begin
   raise EArgumentException.Create('Expected --pause-after in seconds, 0.04..600');
  end;
  aOptions.Request.Flash.PauseFrame:=round(Position*25);
 end else if aName='plan-caption' then begin
  aOptions.Request.Flash.PlanCaption:=TPasLLMUTF8String(aValue);
 end else if aName='plan-caption-file' then begin
  aOptions.Request.Flash.PlanCaption:=TPasLLMUTF8String(Trim(string(ReadLyrics(aValue))));
 end else if aName='plan-caption-prompt' then begin
  aOptions.Request.Flash.PlanCaptionPrompt:=Enabled;
 end else if aName='score-semitones' then begin
  aOptions.Request.Flash.ScoreSemitones:=StrToInt(aValue);
 end else if aName='score-octaves' then begin
  aOptions.Request.Flash.ScoreOctaves:=StrToInt(aValue);
 end else if aName='score-tokens' then begin
  aOptions.Request.Flash.ScoreTokens:=StrToInt(aValue);
 end else if aName='sheetsage' then begin
  aOptions.Request.Flash.TranscriptionModels:=aValue;
 end else if aName='transcribe-only' then begin
  aOptions.Request.Flash.TranscribeOnly:=Enabled;
 end else if aName='solver' then begin
  if (aValue='euler') or (aValue='euler16') or (aValue='euler50') then begin
   aOptions.Request.Flash.Solver:=TPasLLMFlashSolver.Euler;
   if (aValue='euler50') and (aOptions.Request.Steps=0) then begin
    aOptions.Request.Steps:=50;
   end;
  end else if aValue='ab3' then begin
   aOptions.Request.Flash.Solver:=TPasLLMFlashSolver.AB3;
  end else if aValue<>'midpoint' then begin
   raise EArgumentException.Create('Expected --solver=midpoint, euler or ab3');
  end;
 end else if aName='redo' then begin
  aOptions.Request.Flash.Redo:=StrToInt(aValue);
 end else if aName='retake' then begin
  Position:=StrToFloat(aValue,TFormatSettings.Invariant);
  if (not (Position>=0.04)) or (not (Position<=600)) then begin
   raise EArgumentException.Create('Expected --retake in seconds, 0.04..600');
  end;
  aOptions.Request.Flash.RetakeFrame:=round(Position*25);
 end else begin

  // The option prefix selects one of the three independent samplers.
  if Pos('plan-',aName)=1 then begin
   Stage:=TPasLLMFlashStage.Plan;
  end else if Pos('score-',aName)=1 then begin
   Stage:=TPasLLMFlashStage.Score;
  end else if Pos('music-',aName)=1 then begin
   Stage:=TPasLLMFlashStage.Music;
  end else begin
   result:=false;
   exit;
  end;
  Field:=copy(aName,Pos('-',aName)+1,MaxInt);
  Sampling:=aOptions.Request.Flash.Sampling[Stage];
  if Sampling.TopK=0 then begin
   Sampling:=FlashSampling(Stage);
  end;
  if Field='top-k' then begin
   Sampling.TopK:=StrToInt(aValue);
   if Sampling.TopK<1 then begin
    raise EArgumentException.Create('Expected a positive top-k');
   end;
  end else if Field='top-p' then begin
   Sampling.TopP:=StrToFloat(aValue,TFormatSettings.Invariant);
  end else if Field='temperature' then begin
   Sampling.Temperature:=StrToFloat(aValue,TFormatSettings.Invariant);
  end else if Field='penalty' then begin
   Sampling.Penalty:=StrToFloat(aValue,TFormatSettings.Invariant);
  end else if Field='window' then begin
   Sampling.Window:=StrToInt(aValue);
  end else begin
   result:=false;
   exit;
  end;
  aOptions.Request.Flash.Sampling[Stage]:=Sampling;
 end;
end;

// Parse model, prompt, duration and backend options.
function ReadOptions:TPasLLMMusicOptions;
var Index,Separator,TrackCount:TPasLLMInt32;
    Empty:TPasLLMMusicOptions;
    Argument,Name,Value,LyricsFile,ABCFile,Model,Backend,Plan:string;
    MelodyFile,ChordFile,DrumFile,SourceFile,TimbreFile,Task,Seam:string;
    HasMetadata,HasTiming,HasBits,HasQuality,HasTaskOptions,FlashOptions,Preview,HasSeed,Imported:boolean;
    PlanFile,StateFile:string;
    StateInput:TFileStream;
    OutputFormat:TPasLLMAudioFileFormat;

 // A finite number from 0 to 1 of an option
 function Strength(const aName,aValue:string):TPasLLMFloat;
 var Number:TPasLLMDouble;
 begin
  if (not TryStrToFloat(aValue,Number,TFormatSettings.Invariant)) or (not (Number>=0.0)) or (not (Number<=1.0)) then begin
   raise EArgumentException.Create('Expected --'+aName+'=0..1');
  end;
  result:=Number;
 end;

 // A finite number of seconds, zero or more, of an option
 function Seconds(const aName,aValue:string):TPasLLMDouble;
 begin
  if (not TryStrToFloat(aValue,result,TFormatSettings.Invariant)) or (not (result>=0.0)) or IsInfinite(result) then begin
   raise EArgumentException.Create('Expected --'+aName+' in seconds, 0 or more');
  end;
 end;

 // The MIDI reader assigns percussion events to the requested track.
 function MIDI(const aFile:string;const aDrums:boolean):TPasLLMMusicNoteTrack;
 var Stream:TFileStream;
 begin
  Stream:=TFileStream.Create(aFile,fmOpenRead or fmShareDenyWrite);
  try
   result:=PasLLMReadMIDINotes(Stream,aDrums);
  finally
   FreeAndNil(Stream);
  end;
 end;
begin

 // Default to the original Turbo invocation when no model is specified.
 FillChar(Empty,SizeOf(TPasLLMMusicOptions),#0);
 result:=Empty;
 TrackCount:=0;
 Model:='turbo';
 Backend:=GetEnvironmentVariable('PASLLM_BACKEND');

 if Backend='' then begin
  Backend:='cpu';
 end;

 result.Settings.VulkanDevice:=GetEnvironmentVariable('PASLLM_VULKAN_DEVICE');
 result.Request.Seed:=TThread.GetTickCount64;
 result.Encode:=PasLLMAudioDefaultEncodeOptions;
 result.Encode.Tags.Software:='PasLLM';
 LyricsFile:='';
 HasMetadata:=false;
 HasTiming:=false;
 HasBits:=false;
 HasQuality:=false;
 HasTaskOptions:=false;
 FlashOptions:=false;
 HasSeed:=false;
 SourceFile:='';
 TimbreFile:='';
 Task:='';
 Seam:='';

 // Load portable direct inputs first. Never take local paths from a JSON document.
 Imported:=false;
 for Index:=1 to ParamCount do begin
  Argument:=ParamStr(Index);
  if Pos('--inputs-in=',Argument)=1 then begin
   if Imported then begin
    raise EArgumentException.Create('Expected a single --inputs-in');
   end;
   result.Request:=PasLLMFlashReadInputs(ReadLyrics(copy(Argument,13,MaxInt)));
   Imported:=true;
   HasSeed:=true;
   FlashOptions:=true;
  end;
 end;

 // Parse named options without losing spaces, line breaks or equals signs in the text.
 for Index:=1 to ParamCount do begin

  Argument:=ParamStr(Index);
  Separator:=Pos('=',Argument);

  if ((copy(Argument,1,2)<>'--') or (Separator<4)) or (Separator=length(Argument)) then begin
   raise EArgumentException.Create('Expected --option=value. Use --help for usage.');
  end;

  Name:=copy(Argument,3,Separator-3);
  Value:=copy(Argument,Separator+1,MaxInt);

  if Name='inputs-in' then begin
   continue;
  end else if Name='inputs-out' then begin
   FlashOptions:=true;
   result.InputsFile:=Value;
  end else if Name='prompt' then begin
   result.Request.Caption:=TPasLLMUTF8String(Value);
  end else if Name='output' then begin
   result.OutputFile:=Value;
  end else if Name='checkpoints' then begin
   result.Settings.Checkpoints:=Value;
  end else if Name='model' then begin
   Model:=Value;
  end else if Name='latents' then begin
   result.LatentFile:=Value;
  end else if Name='plan' then begin
   Plan:=Value;
  end else if Name='abc-file' then begin
   ABCFile:=Value;
  end else if Name='melody-midi' then begin
   MelodyFile:=Value;
  end else if Name='chord-midi' then begin
   ChordFile:=Value;
  end else if Name='drum-midi' then begin
   DrumFile:=Value;
  end else if Name='steps' then begin
   HasTiming:=true;

   if ((not TryStrToInt(Value,result.Request.Steps)) or (result.Request.Steps<1)) or (result.Request.Steps>200) then begin
    raise EArgumentException.Create('Expected --steps=1..200 (1..20 for turbo)');
   end;
  end else if Name='lyrics' then begin
   result.Request.Lyrics:=TPasLLMUTF8String(Value);
   Imported:=false;
  end else if Name='lyrics-file' then begin
   if Imported then begin
    result.Request.Lyrics:='';
   end;
   LyricsFile:=Value;
  end else if Name='cfg-scale' then begin
   if (not TryStrToFloat(Value,result.Request.GuidanceScale,TFormatSettings.Invariant)) or
      ((not (result.Request.GuidanceScale>=1.0)) or IsInfinite(result.Request.GuidanceScale)) then begin
    raise EArgumentException.Create('Expected a finite --cfg-scale of at least 1');
   end;
  end else if Name='language' then begin
   HasMetadata:=true;
   result.Request.VocalLanguage:=TPasLLMUTF8String(Value);
  end else if Name='bpm' then begin

   HasMetadata:=true;

   if not TryStrToInt(Value,result.Request.BPM) then begin
    FlashOptions:=true;
    result.Request.BPM:=0;
    result.Request.Flash.Tempo:=StrToFloat(Value,TFormatSettings.Invariant);
    if not (result.Request.Flash.Tempo>=0.08) then begin
     raise EArgumentException.Create('Expected Flash --bpm=0.08..300');
    end;
   end else if result.Request.BPM<1 then begin
    raise EArgumentException.Create('Expected a positive integer BPM');
   end;

  end else if Name='duration' then begin
   HasTiming:=true;

   if not TryStrToInt(Value,result.Request.Seconds) then begin
    FlashOptions:=true;
    result.Request.Seconds:=0;
    result.Request.Flash.Duration:=StrToFloat(Value,TFormatSettings.Invariant);
    if not (result.Request.Flash.Duration>=0.08) then begin
     raise EArgumentException.Create('Expected Flash --duration=0.08..600 seconds');
    end;
   end else if (result.Request.Seconds<1) or (result.Request.Seconds>600) then begin
    raise EArgumentException.Create('Expected --duration=1..600 seconds');
   end;
  end else if Name='minimum-duration' then begin
   HasTiming:=true;

   if ((not TryStrToInt(Value,result.Request.MinimumSeconds)) or (result.Request.MinimumSeconds<1)) or
      (result.Request.MinimumSeconds>600) then begin
    raise EArgumentException.Create('Expected --minimum-duration=1..600 seconds');
   end;
  end else if Name='seed' then begin
   HasSeed:=true;
   if (Value[1]='-') or (not TryStrToUInt64(Value,result.Request.Seed)) then begin
    raise EArgumentException.Create('Expected an unsigned integer seed');
   end;
  end else if Name='backend' then begin
   Backend:=Value;
  end else if Name='bits' then begin
   HasBits:=true;
   if (not TryStrToInt(Value,result.Encode.Bits)) or (not (result.Encode.Bits in [16,24,32])) then begin
    raise EArgumentException.Create('Expected --bits=16, 24 or 32');
   end;
  end else if Name='quality' then begin
   HasQuality:=true;
   if (not TryStrToFloat(Value,result.Encode.Quality,TFormatSettings.Invariant)) or IsNan(result.Encode.Quality) or
      IsInfinite(result.Encode.Quality) then begin
    raise EArgumentException.Create('Expected a numeric --quality');
   end;
  end else if Name='source' then begin
   SourceFile:=Value;
  end else if Name='timbre' then begin
   TimbreFile:=Value;
  end else if Name='task' then begin
   Task:=Value;
  end else if Name='repaint-start' then begin
   HasTaskOptions:=true;
   result.Request.RepaintStart:=Seconds(Name,Value);
  end else if Name='repaint-end' then begin
   HasTaskOptions:=true;
   result.Request.RepaintEnd:=Seconds(Name,Value);
  end else if Name='seam' then begin
   HasTaskOptions:=true;
   Seam:=Value;
  end else if Name='cover-strength' then begin
   HasTaskOptions:=true;
   result.Request.CoverStrength:=Strength(Name,Value);
  end else if Name='cover-noise-strength' then begin
   HasTaskOptions:=true;
   result.Request.CoverNoiseStrength:=Strength(Name,Value);
  end else if Name='track' then begin
   HasTaskOptions:=true;
   if TrackCount>=length(result.Request.Tracks) then begin
    SetLength(result.Request.Tracks,(TrackCount*2)+16);
   end;
   result.Request.Tracks[TrackCount]:=TPasLLMUTF8String(Value);
   inc(TrackCount);
  end else if Name='plan-file' then begin
   FlashOptions:=true;
   PlanFile:=Value;
  end else if Name='resume' then begin
   FlashOptions:=true;
   StateFile:=Value;
  end else if FlashOption(Name,Value,result) then begin
   FlashOptions:=true;
  end else begin
   raise EArgumentException.Create('Unknown option --'+Name);
  end;

 end;

 // Validate the requested generation before opening the large checkpoints.
 SetLength(result.Request.Tracks,TrackCount);
 if Model='ace-music-v1-flash' then begin
  Model:='acemusic';
 end;
 if FlashOptions and (Model<>'acemusic') then begin
  raise EArgumentException.Create('Flash options require --model=ace-music-v1-flash');
 end;
 Preview:=result.Request.Flash.PlanOnly or result.Request.Flash.ScoreOnly or result.Request.Flash.TranscribeOnly or
          (result.Request.Flash.PauseFrame>0);
 result.InputsOnly:=(result.InputsFile<>'') and (result.OutputFile='') and (not Preview);
 Preview:=Preview or result.InputsOnly;
 if result.Request.Flash.TranscribeOnly and ((result.ABCFile='') or (SourceFile='') or result.Request.Flash.PlanOnly or
    result.Request.Flash.ScoreOnly or (result.Request.Flash.PauseFrame<>0)) then begin
  raise EArgumentException.Create('Transcription requires --source and --abc-out');
 end;
 if (result.Request.Flash.PauseFrame>0) and (result.StateFile='') then begin
  raise EArgumentException.Create('Pause requires --state-out');
 end;
 if (result.Request.Flash.PlanOnly and (result.PlanFile='')) or
    (result.Request.Flash.ScoreOnly and (result.ABCFile='')) or
    (result.Request.Flash.PlanOnly and result.Request.Flash.ScoreOnly) then begin
  raise EArgumentException.Create('Choose one preview and its --plan-out or --abc-out destination');
 end;
 OutputFormat:=PasLLMAudioOutputFileFormatFromFileName(result.OutputFile);
 if (not Preview) and (OutputFormat=TPasLLMAudioFileFormat.Unknown) then begin
  raise EArgumentException.Create('Supply --output=FILE with .wav, .aif, .aiff, .flac, .mp3, .ogg or .opus');
 end;

 if HasBits and (not (OutputFormat in [TPasLLMAudioFileFormat.WAV,TPasLLMAudioFileFormat.AIFF,TPasLLMAudioFileFormat.FLAC])) then begin
  raise EArgumentException.Create('--bits applies to WAV, AIFF and FLAC output');
 end;

 if HasQuality and (not (OutputFormat in [TPasLLMAudioFileFormat.MPEG,TPasLLMAudioFileFormat.Vorbis,TPasLLMAudioFileFormat.Opus])) then begin
  raise EArgumentException.Create('--quality applies to MP3, Vorbis and Opus output');
 end;

 if HasQuality and (OutputFormat in [TPasLLMAudioFileFormat.MPEG,TPasLLMAudioFileFormat.Opus]) and
    ((result.Encode.Quality<6.0) or (result.Encode.Quality>512.0)) then begin
  raise EArgumentException.Create('Expected --quality=6..512 kbit/s for MP3 and Opus');
 end;

 if HasQuality and (OutputFormat=TPasLLMAudioFileFormat.Vorbis) and
    ((result.Encode.Quality<-1.0) or (result.Encode.Quality>10.0) or (result.Encode.Quality=0.0)) then begin
  raise EArgumentException.Create('Expected --quality=-1..10 other than 0 for Vorbis');
 end;

 if (result.LatentFile='') and (StateFile='') and not result.Request.Flash.TranscribeOnly and
    (Trim(string(result.Request.Caption))='') and
    (Model<>'heartmula') and (Model<>'mulacover') then begin
  raise EArgumentException.Create('Supply --prompt=TEXT and --output=FILE');
 end;

 if (not Preview) and not DirectoryExists(ExtractFileDir(ExpandFileName(result.OutputFile))) then begin
  raise EArgumentException.Create('Output directory does not exist');
 end;

 if Backend='vulkan' then begin
  result.Settings.Backend:=TPasLLMMusicBackend.Vulkan;
 end else if Backend='metal' then begin
  {$if defined(darwin) or defined(macos)}
  if Model<>'acemusic' then begin
   raise EArgumentException.Create('Metal requires --model=ace-music-v1-flash');
  end;
  result.Settings.Backend:=TPasLLMMusicBackend.Metal;
  {$else}
  raise EArgumentException.Create('Metal requires an Apple device');
  {$ifend}
 end else if Backend<>'cpu' then begin
  raise EArgumentException.Create('Unknown music backend '+Backend);
 end;

 if (Model<>'mulacover') and ((MelodyFile<>'') or (ChordFile<>'') or (DrumFile<>'')) then begin
  raise EArgumentException.Create('MIDI files require --model=mulacover');
 end;

 if Model='stable-audio-3' then begin

  // Reject file inputs before opening any files for an instrumental generation.
  if (LyricsFile<>'') or (result.Request.Lyrics<>'') then begin
   raise EArgumentException.Create('Stable Audio 3 takes an instrumental --prompt without --lyrics or --lyrics-file');
  end;
  if HasMetadata or (((result.LatentFile<>'') or (ABCFile<>'')) or (Plan<>'')) then begin
   raise EArgumentException.Create('Describe the Stable Audio 3 tempo and arrangement in --prompt');
  end;
  result.Request.Model:=TPasLLMMusicModel.StableAudio3SmallMusic;

 end else if Model='minimax-music3' then begin

  if HasMetadata or (((result.LatentFile<>'') or (ABCFile<>'')) or (Plan<>'')) then begin
   raise EArgumentException.Create('Use a MiniMax caption for language, tempo and arrangement');
  end;
  result.Request.Model:=TPasLLMMusicModel.MiniMaxMusic3;

 end else if (Model='heartmula') or (Model='mulacover') then begin

  if HasMetadata or (result.LatentFile<>'') or (ABCFile<>'') or (Plan<>'') then begin
   raise EArgumentException.Create('Use style tags, lyrics and optional duration for the HeartMuLa models');
  end;

  if Model='mulacover' then begin
   result.Request.Model:=TPasLLMMusicModel.MuLaCover;
   if MelodyFile='' then begin
    raise EArgumentException.Create('MuLaCover requires --melody-midi=FILE');
   end;
   result.Request.NoteTracks.Melody:=MIDI(MelodyFile,false);
   if ChordFile<>'' then begin
    result.Request.NoteTracks.Chords:=MIDI(ChordFile,false);
   end;
   if DrumFile<>'' then begin
    result.Request.NoteTracks.Drums:=MIDI(DrumFile,true);
   end;
  end else begin
   result.Request.Model:=TPasLLMMusicModel.HeartMuLa;
  end;

 end else if (Model='yue2') or (Model='acemusic') then begin
  if Model='acemusic' then begin
   result.Request.Model:=TPasLLMMusicModel.ACEMusicV1Flash;
   if result.LatentFile<>'' then begin
    raise EArgumentException.Create('--latents requires --model=yue2');
   end;
   if Task='cover' then begin
    result.Request.Task:=TPasLLMMusicTask.Cover;
    Task:='';
   end;
   if SourceFile<>'' then begin
    result.Request.Source:=ReadMusicAudio(SourceFile,48000,result.Request.SourceChannels);
    SourceFile:='';
   end;
   if StateFile<>'' then begin
    StateInput:=TFileStream.Create(StateFile,fmOpenRead or fmShareDenyWrite);
    try
     result.Request.Flash.Resume:=PasLLMLoadFlash(StateInput);
     if not HasSeed then begin
      result.Request.Seed:=result.Request.Flash.Resume.Seed;
     end;
     if result.Request.MinimumSeconds=0 then begin
      result.Request.MinimumSeconds:=result.Request.Flash.Resume.MinimumSeconds;
     end;
     if (result.Request.Lyrics='') and (LyricsFile='') then begin
      result.Request.Lyrics:=result.Request.Flash.Resume.Lyrics;
     end;
    finally
     FreeAndNil(StateInput);
    end;
   end;
   if PlanFile<>'' then begin
    result.Request.Flash.Resume.Plan:=ReadLyrics(PlanFile);
   end;
  end else begin
   result.Request.Model:=TPasLLMMusicModel.YuE2;
  end;

  if HasMetadata and (Model='yue2') then begin
   raise EArgumentException.Create('Include the YuE2 vocal language and tempo in --prompt');
  end;

  if (result.LatentFile<>'') and ((((((result.Request.Caption<>'') or (result.Request.Lyrics<>'')) or (LyricsFile<>'')) or
     (ABCFile<>'')) or (Plan<>'')) or HasTiming) then begin
   raise EArgumentException.Create('A saved latent already contains the musical performance');
  end;

  if Plan='melody' then begin
   result.Request.Plan:=TPasLLMMusicPlan.Melody;
  end else if Plan='full' then begin
   result.Request.Plan:=TPasLLMMusicPlan.Full;
  end else if Plan='off' then begin
   result.Request.Plan:=TPasLLMMusicPlan.Off;
  end else if Plan<>'' then begin
   raise EArgumentException.Create('Expected --plan=off, melody or full');
  end;

  if ABCFile<>'' then begin
   result.Request.ABC:=ReadLyrics(ABCFile);
   if Trim(string(result.Request.ABC))='' then begin
    raise EArgumentException.Create('Empty ABC score');
   end;
  end;

 end else begin

  if Model='xl-base' then begin
   result.Request.Model:=TPasLLMMusicModel.ACEStepXLBase;
  end else if Model='xl-sft' then begin
   result.Request.Model:=TPasLLMMusicModel.ACEStepXLSFT;
  end else if Model='xl-turbo' then begin
   result.Request.Model:=TPasLLMMusicModel.ACEStepXLTurbo;
  end else if Model<>'turbo' then begin
{  raise EArgumentException.Create('Expected turbo, xl-base, xl-sft, yue2, heartmula, mulacover, minimax-music3 or stable-audio-3');}
   raise EArgumentException.Create('Expected turbo, xl-turbo, xl-base, xl-sft, yue2, ace-music-v1-flash, '+
                                   'heartmula, mulacover, minimax-music3 or stable-audio-3');
  end;

  if ((result.LatentFile<>'') or (Plan<>'')) or (ABCFile<>'') then begin
   raise EArgumentException.Create('--latents requires YuE2. --plan and --abc-file require YuE2 or ACE Music v1 Flash');
  end;

  if result.Settings.Checkpoints='' then begin
   result.Settings.Checkpoints:=GetEnvironmentVariable('ACESTEP_CHECKPOINTS');

   if result.Settings.Checkpoints='' then begin
    result.Settings.Checkpoints:='checkpoints';
   end;
  end;

 end;

 // Tasks on a source and the timbre reference belong to ACE-Step; their audio files are read once the model is known
 if (SourceFile<>'') or (TimbreFile<>'') or (Task<>'') or HasTaskOptions then begin
  if not (result.Request.Model in [TPasLLMMusicModel.ACEStepTurbo,TPasLLMMusicModel.ACEStepXLTurbo,TPasLLMMusicModel.ACEStepXLBase,
                                   TPasLLMMusicModel.ACEStepXLSFT]) then begin
   raise EArgumentException.Create('--source, --timbre and --task with its options require an ACE-Step model');
  end;
  if (Task='') or (Task='text') then begin
   result.Request.Task:=TPasLLMMusicTask.TextToMusic;
  end else if Task='repaint' then begin
   result.Request.Task:=TPasLLMMusicTask.Repaint;
  end else if Task='cover' then begin
   result.Request.Task:=TPasLLMMusicTask.Cover;
  end else if Task='lego' then begin
   result.Request.Task:=TPasLLMMusicTask.Lego;
  end else if Task='extract' then begin
   result.Request.Task:=TPasLLMMusicTask.Extract;
  end else if Task='complete' then begin
   result.Request.Task:=TPasLLMMusicTask.Complete;
  end else begin
   raise EArgumentException.Create('Expected --task=text, repaint, cover, lego, extract or complete');
  end;
  if (Seam='') or (Seam='balanced') then begin
   result.Request.Seam:=TPasLLMMusicSeam.Balanced;
  end else if Seam='conservative' then begin
   result.Request.Seam:=TPasLLMMusicSeam.Conservative;
  end else if Seam='aggressive' then begin
   result.Request.Seam:=TPasLLMMusicSeam.Aggressive;
  end else begin
   raise EArgumentException.Create('Expected --seam=balanced, conservative or aggressive');
  end;
  if (result.Request.Task<>TPasLLMMusicTask.TextToMusic) and (SourceFile='') then begin
   raise EArgumentException.Create('--task='+Task+' requires --source=FILE');
  end;
  if SourceFile<>'' then begin
   result.Request.Source:=ReadMusicAudio(SourceFile,48000,result.Request.SourceChannels);
  end;
  if TimbreFile<>'' then begin
   result.Request.Timbre:=ReadMusicAudio(TimbreFile,48000,result.Request.TimbreChannels);
  end;
 end;

 if (result.Request.GuidanceScale<>0.0) and
    (not (TPasLLMMusicFeature.GuidanceScale in PasLLMMusicFeatures(result.Request.Model))) then begin
  raise EArgumentException.Create('--cfg-scale requires --model=heartmula, --model=mulacover or --model=stable-audio-3');
 end;

 // Read the optional lyrics after validating mutually exclusive input sources.
 if LyricsFile<>'' then begin
  if result.Request.Lyrics<>'' then begin
   raise EArgumentException.Create('Choose either --lyrics or --lyrics-file');
  end;

  result.Request.Lyrics:=ReadLyrics(LyricsFile);
 end;

end;

// The CLI owns files and diagnostics; the shared renderer owns model inference.
procedure Generate(const aOptions:TPasLLMMusicOptions);
var Settings:TPasLLMMusicSettings;
    Progress:TPasLLMConsoleProgress;
    Audio:TPasLLMMusicAudio;
    Plan:TPasLLMUTF8String;
begin

 if aOptions.InputsFile<>'' then begin
  WriteTextFile(aOptions.InputsFile,PasLLMFlashWriteInputs(aOptions.Request));
  if aOptions.InputsOnly then begin
   exit;
  end;
 end;
 Settings:=aOptions.Settings;
 Progress:=TPasLLMConsoleProgress.Create(aOptions.Request.Model);

 try
  Settings.OnProgress:=Progress.Report;
  if aOptions.Request.Model=TPasLLMMusicModel.ACEMusicV1Flash then begin
   writeln(ErrOutput,'ACE Music https://acemusic.ai');
   if aOptions.PCMFile<>'' then begin
    Progress.fStream:=TFileStream.Create(aOptions.PCMFile,fmCreate or fmShareDenyWrite);
    Settings.OnAudio:=Progress.Stream;
   end;
   if aOptions.StateFile<>'' then begin
    Progress.fStateFile:=aOptions.StateFile;
    Settings.OnFlashCheckpoint:=Progress.Save;
   end;
  end;

  if aOptions.LatentFile<>'' then begin
   Audio:=PasLLMDecodeYuE2Music(LoadYuE2Latents(aOptions.LatentFile),Settings);
  end else begin
   Audio:=PasLLMGenerateMusic(aOptions.Request,Settings);
  end;
 finally
  FreeAndNil(Progress);
 end;

 Plan:=Audio.Flash.Plan;
 if (Pos('<think>',string(Plan))=1) and (Pos('</think>',string(Plan))>0) then begin
  Plan:=TPasLLMUTF8String(Trim(string(copy(Plan,8,Pos('</think>',string(Plan))-8))))+#10;
 end;
 WriteTextFile(aOptions.PlanFile,Plan);
 WriteTextFile(aOptions.ABCFile,Audio.Flash.ABC);
 if aOptions.Request.Flash.PauseFrame>0 then begin
  writeln(aOptions.StateFile);
  exit;
 end;
 if aOptions.Request.Flash.PlanOnly or aOptions.Request.Flash.ScoreOnly or
    aOptions.Request.Flash.TranscribeOnly then begin
  exit;
 end;
 WriteMusicAudio(aOptions.OutputFile,Audio.Samples,Audio.Channels,Audio.SampleRate,aOptions.Encode);
 writeln(aOptions.OutputFile);

end;

var Options:TPasLLMMusicOptions;
begin
 try
  if (ParamCount=1) and ((ParamStr(1)='--help') or (ParamStr(1)='-h')) then begin
   Help;
  end else begin
   Options:=ReadOptions;
   Generate(Options);
  end;
 except
  on E:Exception do begin
   writeln(ErrOutput,'pasllmmusic: ',E.Message);
   Halt(1);
  end;
 end;
end.
