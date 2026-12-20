program pasllmseparate;
{$ifndef fpc}
 {$apptype console}
{$endif}
{$i PasLLM.inc}

// The separator reads one recording and writes one stereo file per selected instrument family.
uses {$ifdef unix}cthreads,{$endif}
     SysUtils,Math,PasMP,PasLLM.Types,PasLLM.Audio,PasLLM.Audio.Codec,PasLLM.Backend.GPU,
     {$if defined(darwin) or defined(macos)}
     PasLLM.Backend.Metal,
     {$ifend}
     PasLLM.Backend.Vulkan,PasLLM.Arch.DeFormer;

// Input paths, model options and output settings for a single recording.
type TPasLLMOptions=record
      Model:string;
      Source:string;
      Directory:string;
      Backend:string;
      Extension:string;
      Overlap:TPasLLMDouble;
      Selection:TPasLLMDeFormerSelection;
     end;

     // The reporting callback keeps console output separate from the model.
     { TPasLLMProgress }
     TPasLLMProgress=class
      public
       // A sink belongs to one separation run.
       constructor Create;
       // All reports finish before destruction.
       destructor Destroy; override;
       // The count refers to the last completed window.
       procedure Report(const aCompleted,aTotal:TPasLLMSizeInt);
     end;

{ TPasLLMProgress }

// The console owns the progress sink for one run.
constructor TPasLLMProgress.Create;
begin
 inherited Create;
end;

// There are no pending asynchronous messages.
destructor TPasLLMProgress.Destroy;
begin
 inherited Destroy;
end;

// Progress tracks the end of the last decoded window at the model rate.
procedure TPasLLMProgress.Report(const aCompleted,aTotal:TPasLLMSizeInt);
begin
 writeln(ErrOutput,'DeFormer ',(100.0*aCompleted)/aTotal:0:1,'%');
 flush(ErrOutput);
end;

// The same names identify selection arguments and output files.
procedure Usage;
var Source:TPasLLMDeFormerSource;
begin
 writeln('pasllmseparate --model=deformer_s.pt --source=song.wav --output=stems [options]');
 writeln('  --backend=cpu|vulkan',{$if defined(darwin) or defined(macos)}'|metal',{$ifend}' (default cpu)');
 writeln('  --format=wav|flac    32-bit float WAV (default) or 24-bit FLAC');
 writeln('  --overlap=0.5        Fraction of a four-second window shared with the next, in [0,1)');
 writeln('  --stems=NAME,...     Selected stems (default all)');
 write('  ');
 for Source:=low(TPasLLMDeFormerSource) to high(TPasLLMDeFormerSource) do begin
  write(' ',DeFormerNames[Source]);
 end;
 writeln;
end;

// Empty list elements and unknown source names indicate a mistyped selection.
function Selection(const aList:string):TPasLLMDeFormerSelection;
var First,Index:TPasLLMInt32;
    Source:TPasLLMDeFormerSource;
    Name:string;
    Found:boolean;
begin
 result:=[];
 First:=1;
 for Index:=1 to length(aList)+1 do begin
  if (Index>length(aList)) or (aList[Index]=',') then begin

   // Source order is fixed by the model independently of argument order.
   Name:=Trim(copy(aList,First,Index-First));
   Found:=false;
   for Source:=low(TPasLLMDeFormerSource) to high(TPasLLMDeFormerSource) do begin
    if Name=DeFormerNames[Source] then begin
     Include(result,Source);
     Found:=true;
     break;
    end;
   end;

   // A trailing comma also reaches this check with an empty name.
   if not Found then begin
    raise EArgumentException.Create('Unknown stem "'+Name+'"');
   end;
   First:=Index+1;

  end;
 end;
end;

// All options are validated before the checkpoint is opened.
function Options:TPasLLMOptions;
var Index,Separator:TPasLLMInt32;
    Argument,Name,Value:string;
begin

 // The default writes the entire separation at the input sample rate.
 result.Model:='';
 result.Source:='';
 result.Directory:='';
 result.Backend:='cpu';
 result.Extension:='wav';
 result.Overlap:=0.5;
 result.Selection:=DeFormerAll;

 // Every value follows an equals sign, including paths containing spaces.
 for Index:=1 to ParamCount do begin
  Argument:=ParamStr(Index);
  Separator:=pos('=',Argument);
  if (Separator<=3) or (Separator=length(Argument)) then begin
   raise EArgumentException.Create('Expected --option=value, got '+Argument);
  end;
  Name:=copy(Argument,1,Separator-1);
  Value:=copy(Argument,Separator+1,length(Argument));
  if Name='--model' then begin
   result.Model:=Value;
  end else if Name='--source' then begin
   result.Source:=Value;
  end else if Name='--output' then begin
   result.Directory:=IncludeTrailingPathDelimiter(Value);
  end else if Name='--stems' then begin
   result.Selection:=Selection(Value);
  end else if Name='--format' then begin
   if (Value<>'wav') and (Value<>'flac') then begin
    raise EArgumentException.Create('Unknown format '+Value);
   end;
   result.Extension:=Value;
  end else if Name='--overlap' then begin
   result.Overlap:=StrToFloat(Value,TFormatSettings.Invariant);
   if IsNan(result.Overlap) or ((result.Overlap<0.0) or (result.Overlap>=1.0)) then begin
    raise EArgumentException.Create('Overlap must be in [0,1)');
   end;
  end else if Name='--backend' then begin
   if ((Value<>'cpu') and (Value<>'vulkan')){$if defined(darwin) or defined(macos)} and
      (Value<>'metal'){$ifend} then begin
    raise EArgumentException.Create('Unknown backend '+Value);
   end;
   result.Backend:=Value;
  end else begin
   raise EArgumentException.Create('Unknown option '+Name);
  end;
 end;

 // An output directory is required to avoid scattering files in the current directory.
 if ((result.Source='') or (result.Model='')) or (result.Directory='') then begin
  raise EArgumentException.Create('Expected --model, --source and --output');
 end;

end;

// The same paths are checked before inference and used by the encoders.
function Destination(const aOptions:TPasLLMOptions;const aSource:TPasLLMDeFormerSource):string;
begin
 result:=((aOptions.Directory+DeFormerNames[aSource])+'.')+aOptions.Extension;
end;

// The model owns its scratch storage while the caller owns the worker pool and device.
procedure Run(const aOptions:TPasLLMOptions);
var Pool:TPasMP;
    Context:TPasLLMGPUContext;
    Backend:TPasLLMBackendGPU;
    Model:TPasLLMDeFormer;
    Audio:TPasLLMAudioSamples;
    Stems:TPasLLMDeFormerStems;
    Source:TPasLLMDeFormerSource;
    Encode:TPasLLMAudioEncodeOptions;
    Progress:TPasLLMProgress;
    FileName:string;
begin

 // An existing recording must never be overwritten by a stem with the same name.
 for Source:=low(TPasLLMDeFormerSource) to high(TPasLLMDeFormerSource) do begin
  if Source in aOptions.Selection then begin
   FileName:=Destination(aOptions,Source);
   if FileExists(FileName) or DirectoryExists(FileName) then begin
    raise EArgumentException.Create('Output already exists '+FileName);
   end;
  end;
 end;
 Audio:=PasLLMLoadAudioFile(aOptions.Source);
 if not ForceDirectories(aOptions.Directory) then begin
  raise EArgumentException.Create('Cannot create '+aOptions.Directory);
 end;

 // A nil backend selects the CPU path.
 Context:=nil;
 Backend:=nil;
 Model:=nil;
 Progress:=nil;
 Pool:=TPasMP.Create(-1,-1,16);
 try
  if aOptions.Backend='vulkan' then begin
   Context:=TPasLLMVulkanContext.Create('');
   Backend:=TPasLLMBackendVulkan.Create(TPasLLMVulkanContext(Context),Pool);
  end;
  {$if defined(darwin) or defined(macos)}
  if aOptions.Backend='metal' then begin
   Context:=TPasLLMMetalContext.Create;
   Backend:=TPasLLMBackendMetal.Create(TPasLLMMetalContext(Context),Pool);
  end;
  {$ifend}
  Progress:=TPasLLMProgress.Create;
  Model:=TPasLLMDeFormer.Create(aOptions.Model,Pool,Backend);
  Model.OnProgress:=Progress.Report;
  Stems:=Model.Separate(Audio,aOptions.Selection,aOptions.Overlap);
 finally
  FreeAndNil(Model);
  FreeAndNil(Progress);
  FreeAndNil(Backend);
  FreeAndNil(Context);
  FreeAndNil(Pool);
 end;

 // WAV preserves floating-point amplitudes. FLAC uses signed 24-bit samples.
 Encode:=PasLLMAudioDefaultEncodeOptions;
 Encode.Float:=aOptions.Extension='wav';
 if Encode.Float then begin
  Encode.Bits:=32;
 end else begin
  Encode.Bits:=24;
 end;
 for Source:=low(TPasLLMDeFormerSource) to high(TPasLLMDeFormerSource) do begin
  if Source in aOptions.Selection then begin
   FileName:=Destination(aOptions,Source);
   PasLLMSaveAudioFile(FileName,Stems[Source],Encode);
   writeln(FileName);
  end;
 end;

end;

begin
 try
  if (ParamCount=0) or (ParamStr(1)='--help') then begin
   Usage;
  end else begin
   Run(Options);
  end;
 except
  on Error:Exception do begin
   writeln(ErrOutput,'pasllmseparate: ',Error.Message);
   ExitCode:=1;
  end;
 end;
end.
