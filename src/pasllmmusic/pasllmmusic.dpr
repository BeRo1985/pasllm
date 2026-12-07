program pasllmmusic;
{$i PasLLM.inc}

uses {$ifdef unix}cthreads,{$endif}
     SysUtils,Classes,Math,PasLLM.Types,PasLLM.Music,PasLLM.Music.Score,PasLLM.Music.MIDI,PasLLMMusicIO;

type TPasLLMMusicOptions=record
      Request:TPasLLMMusicRequest;
      Settings:TPasLLMMusicSettings;
      OutputFile:string;
      LatentFile:string;
     end;

     { TPasLLMConsoleProgress }
     TPasLLMConsoleProgress=class
      private
       fStarted:TPasLLMUInt64;
       fLastReport:TPasLLMUInt64;
       fModel:TPasLLMMusicModel;
      public
       constructor Create(const aModel:TPasLLMMusicModel);
       destructor Destroy; override;
       procedure Report(const aStage:TPasLLMMusicStage;const aCompleted,aTotal:TPasLLMInt32;const aMessage:string);
     end;

{ TPasLLMConsoleProgress }

constructor TPasLLMConsoleProgress.Create(const aModel:TPasLLMMusicModel);
begin

 inherited Create;

 fModel:=aModel;

end;

destructor TPasLLMConsoleProgress.Destroy;
begin
 inherited Destroy;
end;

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

procedure Help;
begin
 writeln('pasllmmusic --prompt="music description" --output=song.wav [options]');
 writeln('  --checkpoints=DIR   ACE-Step checkpoints or parent of YuE2-3B and YuE2-Vae (default: local HF cache for YuE2)');
{writeln('  --model=NAME        turbo (default), xl-base, xl-sft, yue2, heartmula, mulacover, minimax-music3 or stable-audio-3');}
 writeln('  --model=NAME        turbo (default), xl-turbo, xl-base, xl-sft, yue2, heartmula, mulacover, minimax-music3 or stable-audio-3');
 writeln('  HeartMuLa models use --checkpoints=DIR or HEARTMULA_CHECKPOINTS (default ckpt)');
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
 writeln('  --seed=N            Repeatable noise seed (default generated at startup)');
 writeln('  --backend=cpu|vulkan  Inference backend (PASLLM_BACKEND or cpu)');
 writeln('  --lyrics=TEXT       Lyrics, including optional section tags (default instrumental)');
 writeln('  --lyrics-file=FILE  Read UTF-8 lyrics from a file instead');
 writeln('  --cfg-scale=N       Guidance scale, minimum 1 (HeartMuLa 3.0, MuLaCover 1.5, Stable Audio 3 Small Music Base 7.0)');
 writeln('  --language=CODE     ACE-Step vocal language (default en). For other models use --prompt.');
 writeln('  --bpm=N             ACE-Step tempo. For other models describe the tempo in --prompt.');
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

 result:=StringReplace(result,#13#10,#10,[rfReplaceAll]);

end;

// Parse model, prompt, duration and backend options.
function ReadOptions:TPasLLMMusicOptions;
var Index,Separator:TPasLLMInt32;
    Argument,Name,Value,LyricsFile,ABCFile,Model,Backend,Plan:string;
    MelodyFile,ChordFile,DrumFile:string;
    HasMetadata,HasTiming:boolean;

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
 result:=Default(TPasLLMMusicOptions);
 Model:='turbo';
 Backend:=GetEnvironmentVariable('PASLLM_BACKEND');

 if Backend='' then begin
  Backend:='cpu';
 end;

 result.Settings.VulkanDevice:=GetEnvironmentVariable('PASLLM_VULKAN_DEVICE');
 result.Request.Seed:=TThread.GetTickCount64;
 LyricsFile:='';
 HasMetadata:=false;
 HasTiming:=false;

 // Parse named options without losing spaces, line breaks or equals signs in the text.
 for Index:=1 to ParamCount do begin

  Argument:=ParamStr(Index);
  Separator:=Pos('=',Argument);

  if ((copy(Argument,1,2)<>'--') or (Separator<4)) or (Separator=length(Argument)) then begin
   raise EArgumentException.Create('Expected --option=value. Use --help for usage.');
  end;

  Name:=copy(Argument,3,Separator-3);
  Value:=copy(Argument,Separator+1,MaxInt);

  if Name='prompt' then begin
   result.Request.Caption:=Value;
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
   result.Request.Lyrics:=Value;
  end else if Name='lyrics-file' then begin
   LyricsFile:=Value;
  end else if Name='cfg-scale' then begin
   if (not TryStrToFloat(Value,result.Request.GuidanceScale,TFormatSettings.Invariant)) or
      ((not (result.Request.GuidanceScale>=1.0)) or IsInfinite(result.Request.GuidanceScale)) then begin
    raise EArgumentException.Create('Expected a finite --cfg-scale of at least 1');
   end;
  end else if Name='language' then begin
   HasMetadata:=true;
   result.Request.VocalLanguage:=Value;
  end else if Name='bpm' then begin

   HasMetadata:=true;

   if (not TryStrToInt(Value,result.Request.BPM)) or (result.Request.BPM<1) then begin
    raise EArgumentException.Create('Expected a positive integer BPM');
   end;

  end else if Name='duration' then begin
   HasTiming:=true;

   if ((not TryStrToInt(Value,result.Request.Seconds)) or (result.Request.Seconds<1)) or (result.Request.Seconds>600) then begin
    raise EArgumentException.Create('Expected --duration=1..600 seconds');
   end;
  end else if Name='seed' then begin
   if (Value[1]='-') or (not TryStrToUInt64(Value,result.Request.Seed)) then begin
    raise EArgumentException.Create('Expected an unsigned integer seed');
   end;
  end else if Name='backend' then begin
   Backend:=Value;
  end else begin
   raise EArgumentException.Create('Unknown option --'+Name);
  end;

 end;

 // Validate the requested generation before opening the large checkpoints.
 if not SameText(ExtractFileExt(result.OutputFile),'.wav') then begin
  raise EArgumentException.Create('Supply --output=FILE.wav');
 end;

 if (result.LatentFile='') and (Trim(result.Request.Caption)='') and (Model<>'heartmula') and (Model<>'mulacover') then begin
  raise EArgumentException.Create('Supply --prompt=TEXT and --output=FILE.wav');
 end;

 if not DirectoryExists(ExtractFileDir(ExpandFileName(result.OutputFile))) then begin
  raise EArgumentException.Create('Output directory does not exist');
 end;

 if (Backend<>'cpu') and (Backend<>'vulkan') then begin
  raise EArgumentException.Create('Expected --backend=cpu or --backend=vulkan');
 end;

 if Backend='vulkan' then begin
  result.Settings.Backend:=TPasLLMMusicBackend.Vulkan;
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

 end else if Model='yue2' then begin
  result.Request.Model:=TPasLLMMusicModel.YuE2;

  if HasMetadata then begin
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
   if Trim(result.Request.ABC)='' then begin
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
   raise EArgumentException.Create('Expected turbo, xl-turbo, xl-base, xl-sft, yue2, heartmula, mulacover, minimax-music3 or stable-audio-3');
  end;

  if ((result.LatentFile<>'') or (Plan<>'')) or (ABCFile<>'') then begin
   raise EArgumentException.Create('--latents, --plan and --abc-file require --model=yue2');
  end;

  if result.Settings.Checkpoints='' then begin
   result.Settings.Checkpoints:=GetEnvironmentVariable('ACESTEP_CHECKPOINTS');

   if result.Settings.Checkpoints='' then begin
    result.Settings.Checkpoints:='checkpoints';
   end;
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
begin

 Settings:=aOptions.Settings;
 Progress:=TPasLLMConsoleProgress.Create(aOptions.Request.Model);

 try
  Settings.OnProgress:=Progress.Report;

  if aOptions.LatentFile<>'' then begin
   Audio:=PasLLMDecodeYuE2Music(LoadYuE2Latents(aOptions.LatentFile),Settings);
  end else begin
   Audio:=PasLLMGenerateMusic(aOptions.Request,Settings);
  end;
 finally
  FreeAndNil(Progress);
 end;

 WriteStereoWAV(aOptions.OutputFile,Audio.Samples,Audio.SampleRate);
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
