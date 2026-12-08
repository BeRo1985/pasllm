program pasllmcli;
{$ifdef fpc}
 {$mode delphi}
{$endif}
{$ifdef win32}
 {$apptype console}
{$endif}
{$ifdef win64}
 {$apptype console}
{$endif}
{$scopedenums on}

uses
{$ifdef fpc}
{$ifdef unix}
  cmem,
  cthreads,
{$endif}
{$endif}
  SysUtils,
  Classes,
  PasMP,
  PasJSON,
  PasLLM,
  PasLLM.Speculative,
  PasLLM.Application,
  PasLLM.CLI.Image,
  PasLLM.CLI.Audio,
  PasLLM.Hub,
  Pinja;

type { TPasLLMCLIInstance }
     TPasLLMCLIInstance=class
      public
       type TArgument=record
             Name:TPasLLMUTF8String;
             Value:TPasLLMUTF8String;
            end;
            PArgument=^TArgument;
            TArguments=array of TArgument;
            TMode=
             (
              None,
              Chat,
              Generate,
              Study,
              Download
             );
      private
       fArguments:TArguments;
       fOptions:TPasLLMApplicationOptions;
       fHelp:boolean;
       fPlacementStats:boolean;
       fOwnedWorkerPool:TPasMP;
       fPasLLMInstance:TPasLLM;  
       fPasLLMModel:TPasLLMModel;
       fPasLLMModelInferenceInstance:TPasLLMModelInferenceInstance;
       fChatSession:TPasLLMModelInferenceInstance.TChatSession;
       fMode:TMode;
       fTavilyKey:TPasLLMUTF8String;
       fModel:TPasLLMUTF8String;
       fSystemPrompt:TPasLLMUTF8String;
       fPrompt:TPasLLMUTF8String;
       fMedia:TArguments;
       fImageCount:TPasLLMSizeInt;
       fAudioCount:TPasLLMSizeInt;
       fQuitAfterPrompt:Boolean;
       fTools:Boolean;
       fTemperature:TPasLLMDouble;
       fTopP:TPasLLMDouble;
       fTopK:TPasLLMInt32;
       fMinP:TPasLLMDouble;
       fSpeculativeMode:TPasLLMSpeculativeMode;
       fDraftModel:TPasLLMUTF8String;
       fDraftMaximum:TPasLLMInt32;
       fDraftAdaptive:Boolean;
       fLookupNGram:TPasLLMInt32;
       fSpeculativeStatistics:Boolean;
       fSeed:TPasLLMUInt64;
       fPenaltyLastN:TPasLLMSizeInt;
       fPenaltyRepeat:TPasLLMDouble;
       fPenaltyFrequency:TPasLLMDouble;
       fPenaltyPresence:TPasLLMDouble;
       fPath:TPasLLMUTF8String;
       fSteps:TPasLLMSizeInt;
       fContextSize:TPasLLMSizeInt;
       fRepository:TPasLLMUTF8String;
       fRevision:TPasLLMUTF8String;
       fIncludes:TPasLLMUTF8String;
       fOutput:TPasLLMUTF8String;
       fDownloadPercent:TPasLLMInt64;
       fDownloadCompleted:TPasLLMUTF8String;
       function DefaultOnInput(const aSender:TPasLLMModelInferenceInstance.TChatSession;const aPrompt:TPasLLMUTF8String):TPasLLMUTF8String;
       procedure DefaultOnSideTurn(const aSender:TPasLLMModelInferenceInstance.TChatSession;const aSide:TPasLLMUTF8String);
       procedure ParseArguments;
       function ModelFile(const aFileName:TPasLLMUTF8String):TPasLLMUTF8String;
       procedure GenerateMedia;
       procedure LoadToolConfiguration;
       function DownloadProgress(const aSender:TPasLLMHub;const aFile:TPasLLMHubFile;
                                 const aFileDone,aFileTotal,aDone,aTotal:TPasLLMInt64):boolean;
       procedure DownloadRepository;
      public
       constructor Create;
       destructor Destroy; override;
       procedure Run;
     end;

constructor TPasLLMCLIInstance.Create;
var TestModel:TPasLLMUTF8String;
begin
 inherited Create;
 fMode:=TMode.None;
 fTavilyKey:='';
 fModel:='';
 fSystemPrompt:='';
 fPrompt:='';
 fQuitAfterPrompt:=false;
 fTools:=false;
 fTemperature:=0.6;
 fTopP:=0.9;
 fTopK:=0;
 fMinP:=0.0;
 fSpeculativeMode:=TPasLLMSpeculativeMode.Off;
 fDraftModel:='';
 fDraftMaximum:=8;
 fDraftAdaptive:=true;
 fLookupNGram:=3;
 fSpeculativeStatistics:=false;
 fSeed:=0;
 fPenaltyLastN:=0;
 fPenaltyRepeat:=1.0;
 fPenaltyFrequency:=0.0;
 fPenaltyPresence:=0.0;
 fPath:='';
 fSteps:=0;
 fContextSize:=4096;
 fRepository:='';
 fRevision:='';
 fIncludes:='';
 fOutput:='';
 fDownloadPercent:=-1;
 fDownloadCompleted:='';
 fOptions:=TPasLLMApplicationOptions.FromEnvironment;
 ParseArguments;
 if fHelp or (fMode=TMode.Download) then begin
  exit;
 end;
 if length(fModel)=0 then begin
// fModel:='qwen2.5_0.5b_instruct_q80.safetensors';
  fModel:='llama32_1b_instruct_abliterated_q40nl.safetensors';
//fModel:='qwen3_4b_instruct_q40nl.safetensors';
 end;
 if not PasLLMModelSourceExists(fModel) then begin
  TestModel:=IncludeTrailingPathDelimiter(ExtractFilePath(ParamStr(0)))+fModel;
  if PasLLMModelSourceExists(TestModel) then begin
   fModel:=TestModel;
  end else begin
   TestModel:=IncludeTrailingPathDelimiter(IncludeTrailingPathDelimiter(ExtractFilePath(ParamStr(0)))+'models')+fModel;
   if PasLLMModelSourceExists(TestModel) then begin
    fModel:=TestModel;
   end else begin
    raise Exception.Create('Model file not found: '+ExtractFileName(fModel));
   end;
  end;
 end;
 if fSteps<=0 then begin
  fSteps:=0;
 end;
 if fMode=TMode.None then begin
  fMode:=TMode.Chat;
 end;
 if (length(fMedia)>0) and (fMode<>TMode.Generate) then begin
  raise EArgumentException.Create('--image and --audio require generate mode');
 end;
end;

destructor TPasLLMCLIInstance.Destroy;
begin
 FreeAndNil(fOwnedWorkerPool);
 inherited Destroy;
end;

procedure TPasLLMCLIInstance.ParseArguments;
var Index,Count,ArgumentIndex,SplitterPosition,MediaCount:TPasLLMSizeInt;
    Code:TPasLLMInt32;
    Argument:PArgument;
    ArgumentString,Name,Value:TPasLLMUTF8String;
    StringList,OtherStringList:TStringList;
begin

 // Read arguments from command line, files or standard input
 Count:=0;
 fArguments:=nil;
 try
  StringList:=TStringList.Create;
  try
   Index:=1;
   while Index<=ParamCount do begin
    ArgumentString:=Trim(ParamStr(Index));
    if length(ArgumentString)>0 then begin
     if (ArgumentString[1]='@') then begin
      ArgumentString:=Copy(ArgumentString,2,length(ArgumentString)-1);
      if (ArgumentString='-') or FileExists(ArgumentString) then begin
       OtherStringList:=TStringList.Create;
       try
        if ArgumentString='-'  then begin         
         // Load arguments from standard input until empty line or EOF
         while not EOF do begin
          ReadLn(ArgumentString);
          ArgumentString:=Trim(ArgumentString);
          if length(ArgumentString)=0 then begin
           break;
          end;
          OtherStringList.Add(ArgumentString);
         end;
        end else begin 
         // Load arguments from file
         OtherStringList.LoadFromFile(ArgumentString);
        end;
        StringList.AddStrings(OtherStringList);
       finally
        FreeAndNil(OtherStringList);
       end;
      end;
     end else begin
      StringList.Add(ArgumentString);
     end;
    end;
    inc(Index);
   end;
 { StringList.TextLineBreakStyle:=tlbsLF;
   StringList.StrictDelimiter:=true;
   StringList.Delimiter:=' ';}
   for Index:=0 to StringList.Count-1 do begin
    ArgumentString:=Trim(StringList[Index]);
    if length(ArgumentString)>0 then begin
     if (ArgumentString[1]='-') or (ArgumentString[1]='/') then begin
      ArgumentString:=Copy(ArgumentString,2,length(ArgumentString)-1);
      if (ArgumentString[1]='-') or (ArgumentString[1]='/') then begin
       ArgumentString:=Copy(ArgumentString,2,length(ArgumentString)-1);
      end;
      SplitterPosition:=Pos('=',ArgumentString);
      if SplitterPosition>0 then begin
       Name:=Trim(Copy(ArgumentString,1,SplitterPosition-1));
       Value:=Trim(Copy(ArgumentString,SplitterPosition+1,length(ArgumentString)-SplitterPosition));
       if (length(Value)>1) and (Value[1]='"') and (Value[length(Value)]='"') then begin
        Value:=Trim(Copy(Value,2,length(Value)-2));
       end;
      end else begin
       Name:=Trim(ArgumentString);
       Value:='';
      end;
      ArgumentIndex:=Count;
      inc(Count);
      if length(fArguments)<Count then begin
       SetLength(fArguments,Count*2);
      end;
      Argument:=@fArguments[ArgumentIndex];
      Argument^.Name:=Name;
      Argument^.Value:=Value;
     end else begin
      if fMode=TMode.None then begin
       // Mode
       Name:=LowerCase(ArgumentString);
       if Name='chat' then begin
        fMode:=TMode.Chat;
       end else if Name='generate' then begin
        fMode:=TMode.Generate;
       end else if Name='study' then begin
        fMode:=TMode.Study;
       end else if Name='download' then begin
        fMode:=TMode.Download;
       end else begin
        fMode:=TMode.Chat; // Default to chat
       end;
      end else if fMode=TMode.Download then begin
       // Repository to download
       if length(fRepository)>0 then begin
        raise EArgumentException.Create('download takes one repository');
       end;
       fRepository:=ArgumentString;
      end else begin
       // Prompt
       if length(fPrompt)>0 then begin
        fPrompt:=fPrompt+' '+ArgumentString;
       end else begin
        fPrompt:=ArgumentString;
       end;
      end;
     end;
    end;
   end;
  finally
   FreeAndNil(StringList);
  end;
 finally
  SetLength(fArguments,Count);
 end;

 // Process arguments
 SetLength(fMedia,Count);
 MediaCount:=0;
 for Index:=0 to Count-1 do begin
  Argument:=@fArguments[Index];
  if (Argument^.Name='help') or (Argument^.Name='h') then begin
   fHelp:=true;
  end else if Argument^.Name='backend' then begin
   fOptions.Backend:=Argument^.Value;
  end else if Argument^.Name='cpu-cores' then begin
   if Trim(Argument^.Value)='' then begin
    raise EArgumentException.Create('--cpu-cores requires default or physical');
   end;
   fOptions.CPUCores:=Argument^.Value;
  end else if Argument^.Name='cpu-activations' then begin
   if Trim(Argument^.Value)='' then begin
    raise EArgumentException.Create('--cpu-activations requires f32 or q8_k');
   end;
   fOptions.CPUActivations:=Argument^.Value;
  end else if Argument^.Name='device-layers' then begin
   fOptions.DeviceLayers:=Argument^.Value;
  end else if Argument^.Name='language-placement' then begin
   fOptions.LanguagePlacement:=Argument^.Value;
  end else if Argument^.Name='placement-stats' then begin
   fPlacementStats:=true;
  end else if Argument^.Name='expert-cache-mib' then begin
   fOptions.ExpertCacheMiB:=Argument^.Value;
  end else if Argument^.Name='dense-cache-mib' then begin
   fOptions.DenseCacheMiB:=Argument^.Value;
  end else if Argument^.Name='mmproj' then begin
   fOptions.VisionProjector:=Argument^.Value;
  end else if (Argument^.Name='image') or (Argument^.Name='audio') then begin
   if Argument^.Value='' then begin
    raise EArgumentException.Create('--'+Argument^.Name+' requires a file name');
   end;
   fMedia[MediaCount]:=Argument^;
   inc(MediaCount);
   if Argument^.Name='image' then begin
    inc(fImageCount);
   end else begin
    inc(fAudioCount);
   end;
  end else if Argument^.Name='vulkan-device' then begin
   fOptions.VulkanDevice:=Argument^.Value;
  end else if Argument^.Name='model' then begin
   fModel:=Argument^.Value;
  end else if Argument^.Name='steps' then begin
   fSteps:=StrToIntDef(Argument^.Value,0);
  end else if Argument^.Name='context-size' then begin
   fContextSize:=StrToIntDef(Argument^.Value,4096); 
  end else if Argument^.Name='tavily-key' then begin
   fTavilyKey:=Argument^.Value;
  end else if Argument^.Name='system-prompt' then begin
   fSystemPrompt:=Argument^.Value;
  end else if Argument^.Name='prompt' then begin
   fPrompt:=Argument^.Value;
  end else if Argument^.Name='quit-after-prompt' then begin
   fQuitAfterPrompt:=(Argument^.Value='1') or (LowerCase(Argument^.Value)='true') or (length(Argument^.Value)=0);
  end else if Argument^.Name='tools' then begin
   fTools:=(Argument^.Value='1') or (LowerCase(Argument^.Value)='true') or (length(Argument^.Value)=0); 
  end else if Argument^.Name='temperature' then begin
   Val(Argument^.Value,fTemperature,Code);
   if Code=0 then begin
    if fTemperature<0 then begin
     fTemperature:=0;
    end else if fTemperature>1 then begin
     fTemperature:=1;
    end;
   end else begin
    fTemperature:=0.6;
   end;
  end else if Argument^.Name='top-p' then begin
   Val(Argument^.Value,fTopP,Code);
   if Code=0 then begin
    if fTopP<0 then begin
     fTopP:=0;
    end else if fTopP>1 then begin
     fTopP:=1;
    end;
   end else begin
    fTopP:=0.9;
   end;
  end else if Argument^.Name='top-k' then begin
   fTopK:=StrToIntDef(Argument^.Value,0);
   if fTopK<0 then begin
    fTopK:=0;
   end;
  end else if Argument^.Name='min-p' then begin
   Val(Argument^.Value,fMinP,Code);
   if (Code<>0) or (fMinP<0.0) then begin
    fMinP:=0.0;
   end else if fMinP>1.0 then begin
    fMinP:=1.0;
   end;
  end else if Argument^.Name='speculative' then begin
   if length(Argument^.Value)=0 then begin
    fSpeculativeMode:=TPasLLMSpeculativeMode.Auto;
   end else if not PasLLMSpeculativeModeFromString(Argument^.Value,fSpeculativeMode) then begin
    raise EArgumentException.Create('--speculative requires off, auto, lookup, draft or mtp');
   end;
  end else if Argument^.Name='draft-model' then begin
   fDraftModel:=Argument^.Value;
  end else if Argument^.Name='draft-max' then begin
   fDraftMaximum:=StrToIntDef(Argument^.Value,8);
   if fDraftMaximum<0 then begin
    fDraftMaximum:=0;
   end;
  end else if Argument^.Name='draft-fixed' then begin
   fDraftAdaptive:=not ((Argument^.Value='1') or (LowerCase(Argument^.Value)='true') or (length(Argument^.Value)=0));
  end else if Argument^.Name='lookup-ngram' then begin
   fLookupNGram:=StrToIntDef(Argument^.Value,3);
   if fLookupNGram<1 then begin
    fLookupNGram:=1;
   end;
  end else if Argument^.Name='speculative-stats' then begin
   fSpeculativeStatistics:=true;
  end else if Argument^.Name='seed' then begin
   fSeed:=StrToUInt64Def(Argument^.Value,0); 
  end else if Argument^.Name='penalty-last-n' then begin
   fPenaltyLastN:=StrToIntDef(Argument^.Value,0);
   if fPenaltyLastN<0 then begin
    fPenaltyLastN:=0;
   end;
  end else if Argument^.Name='penalty-repeat' then begin
   Val(Argument^.Value,fPenaltyRepeat,Code);
   if Code<>0 then begin
    fPenaltyRepeat:=1.0;
   end;
   if fPenaltyRepeat<0.0 then begin
    fPenaltyRepeat:=0.0;
   end;
  end else if Argument^.Name='penalty-frequency' then begin
   Val(Argument^.Value,fPenaltyFrequency,Code);
   if Code<>0 then begin
    fPenaltyFrequency:=0.0;
   end;
   if fPenaltyFrequency<0.0 then begin
    fPenaltyFrequency:=0.0;
   end;
  end else if Argument^.Name='penalty-presence' then begin 
   Val(Argument^.Value,fPenaltyPresence,Code);
   if Code<>0 then begin
    fPenaltyPresence:=0.0;
   end;
   if fPenaltyPresence<0.0 then begin
    fPenaltyPresence:=0.0;
   end;
  end else if Argument^.Name='path' then begin
   fPath:=Argument^.Value;
  end else if Argument^.Name='revision' then begin
   fRevision:=Argument^.Value;
  end else if Argument^.Name='include' then begin
   if length(fIncludes)>0 then begin
    fIncludes:=(fIncludes+',')+Argument^.Value;
   end else begin
    fIncludes:=Argument^.Value;
   end;
  end else if Argument^.Name='output' then begin
   fOutput:=Argument^.Value;
  end else if (Argument^.Name='help') or (Argument^.Name='h') or (Argument^.Name='?') then begin
   Writeln('PasLLM Command Line Interface');
   Writeln('Usage: pasllmcli [options] [mode] ([prompt])');
   Writeln('Modes:');
   Writeln('  chat                      Start an interactive chat session (default)');
   Writeln('  generate                  Generate text from a prompt');
   Writeln('  study                     Study text files in a directory');
   Writeln('  download REPO             Download files of a Hugging Face model repository (token from HF_TOKEN)');
   Writeln('Options:');
   Writeln('  -model=FILE               Model file to use');
   Writeln('  -steps=N                  Number of steps/tokens to generate (default: 0 = until end)');
   Writeln('  -context-size=N           Context size in tokens (default: 4096)');
   Writeln('  --cpu-cores=default|physical  Worker CPU selection (physical requires Linux)');
   Writeln('  --cpu-activations=f32|q8_k   GGUF decode activation precision (default: q8_k)');
   Writeln('  -tavily-key=KEY           Tavily API key for web search tool');
   Writeln('  -system-prompt=TEXT       System prompt for chat mode (default: "You are a helpful assistant.")');
   Writeln('  -prompt=TEXT              Prompt for generate mode or initial prompt for chat mode');
   Writeln('  --image=FILE              Image for generate mode, repeat for multiple images');
   Writeln('  --audio=FILE              WAV, AIFF, FLAC, MP3, Ogg Vorbis or Opus for Gemma 4, up to 30 seconds per clip');
   Writeln('  -quit-after-prompt        Quit after initial prompt in chat mode');
   Writeln('  -tools                    Enable tools in chat mode (default: disabled, when enabled, tools.json is used if present)');
   Writeln('  -temperature=FLOAT        Sampling temperature (0.0 to 1.0, default: 0.6)');
   Writeln('  -top-p=FLOAT              Top-p sampling (0.0 to 1.0, default: 0.9)');
   Writeln('  -top-k=N                  Keep the N most likely tokens before top-p (default: 0 = off)');
   Writeln('  -min-p=FLOAT              Drop tokens below FLOAT times the most likely one (0.0 to 1.0, default: 0.0 = off)');
   Writeln('  --speculative=MODE        Speculative decoding in chat and generate mode, for every decoder:');
   Writeln('                            off, auto, lookup, draft or mtp (default: off, without MODE: auto).');
   Writeln('                            auto takes the MTP head of the model, otherwise --draft-model, otherwise');
   Writeln('                            lookup, and decodes single steps where drafts would not pay.');
   Writeln('                            mtp needs a model with MTP layers (Qwen3.5/3.6 MTP GGUF, Qwen4).');
   Writeln('  --draft-model=FILE        Draft model with the same tokenizer, for --speculative=draft or auto');
   Writeln('  --draft-max=N             Most draft tokens per verification (default: 8)');
   Writeln('  --draft-fixed             Always draft --draft-max tokens instead of the depth with the most');
   Writeln('                            expected tokens per second from acceptance rate and measured costs');
   Writeln('  --lookup-ngram=N          Longest n-gram the prompt lookup matches (default: 3)');
   Writeln('  --speculative-stats       Print rounds, drafted and accepted tokens and the depth on the error output');
   Writeln('  -seed=N                   Random seed (default: 0 = random)');
   Writeln('  -penalty-last-n=N         Penalty last N tokens (default: 0 = disabled)');
   Writeln('  -penalty-repeat=FLOAT     Penalty repeat factor (default: 1.0)');
   Writeln('  -penalty-frequency=FLOAT  Penalty frequency factor (default: 0.0)');
   Writeln('  -penalty-presence=FLOAT   Penalty presence factor (default: 0.0)');
   Writeln('  -path=DIR                 File path for study mode');
   Writeln('  --revision=NAME           Branch, tag or commit for download mode (default: main)');
   Writeln('  --include=PATTERN,...     Files for download mode, * and ? as wildcards (default: all files)');
   Writeln('  --output=DIR              Folder for download mode (default: the repository with / as --)');
   Writeln('  -help / -h / -?           Show this help message');
   Halt(0);
  end;
 end;
 SetLength(fMedia,MediaCount);

end;

// A model file as given, beside the program or in its models folder
function TPasLLMCLIInstance.ModelFile(const aFileName:TPasLLMUTF8String):TPasLLMUTF8String;
var Folder:TPasLLMUTF8String;
begin
 result:=aFileName;
 if not PasLLMModelSourceExists(result) then begin
  Folder:=IncludeTrailingPathDelimiter(ExtractFilePath(ParamStr(0)));
  if PasLLMModelSourceExists(Folder+aFileName) then begin
   result:=Folder+aFileName;
  end else if PasLLMModelSourceExists(IncludeTrailingPathDelimiter(Folder+'models')+aFileName) then begin
   result:=IncludeTrailingPathDelimiter(Folder+'models')+aFileName;
  end else begin
   raise Exception.Create('Model file not found: '+ExtractFileName(aFileName));
  end;
 end;
end;
 
procedure TPasLLMCLIInstance.LoadToolConfiguration;
var JSONFileName:TPasLLMUTF8String;
    JSONStream:TMemoryStream;
    JSONContentItem,JSONItem:TPasJSONItem;
begin
 JSONFileName:=IncludeTrailingPathDelimiter(ExtractFilePath(ChangeFileExt(ParamStr(0),'')))+'tools.json';
{if not FileExists(JSONFileName) then begin
  JSONFileName:=GetAppDataLocalStoragePath(ChangeFileExt(ParamStr(0),''))+'tools.json';
 end;}
 if FileExists(JSONFileName) then begin
  JSONStream:=TMemoryStream.Create;
  try
   JSONStream.LoadFromFile(JSONFileName);
   JSONStream.Seek(0,soBeginning);
   JSONContentItem:=TPasJSON.Parse(JSONStream);
   if assigned(JSONContentItem) then begin
    try
     if JSONContentItem is TPasJSONItemObject then begin
      JSONItem:=TPasJSONItemObject(JSONContentItem).Properties['tavily_key'];
      if assigned(JSONItem) then begin
       fTavilyKey:=TPasJSON.GetString(JSONItem,fTavilyKey);
      end;
      JSONItem:=TPasJSONItemObject(JSONContentItem).Properties['mcp'];
      if assigned(JSONItem) then begin
       fChatSession.LoadMCPServersFromJSON(JSONItem);
      end;
     end;
    finally
     FreeAndNil(JSONContentItem);
    end;
   end;
  finally
   FreeAndNil(JSONStream);
  end;
 end;
end;

function TPasLLMCLIInstance.DefaultOnInput(const aSender:TPasLLMModelInferenceInstance.TChatSession;const aPrompt:TPasLLMUTF8String):TPasLLMUTF8String;
begin
 if length(fPrompt)>0 then begin
  result:=fPrompt;
  fPrompt:='';
 end else if fQuitAfterPrompt then begin
  result:='/quit';
 end else begin
  Write(aPrompt);
  ReadLn(result);
 end;
end;

procedure TPasLLMCLIInstance.DefaultOnSideTurn(const aSender:TPasLLMModelInferenceInstance.TChatSession;const aSide:TPasLLMUTF8String);
begin

end;

// Shows the percentage of the current file on the error output, and every file once when it is complete
function TPasLLMCLIInstance.DownloadProgress(const aSender:TPasLLMHub;const aFile:TPasLLMHubFile;
                                             const aFileDone,aFileTotal,aDone,aTotal:TPasLLMInt64):boolean;
var Percent:TPasLLMInt64;
begin
 if aFileDone>=aFileTotal then begin
  if aFile.Path<>fDownloadCompleted then begin
   WriteLn(ErrOutput,#13,aFile.Path,': ',aFileTotal,' bytes');
   fDownloadCompleted:=aFile.Path;
  end;
  fDownloadPercent:=-1;
 end else begin
  Percent:=(aFileDone*100) div aFileTotal;
  if Percent<>fDownloadPercent then begin
   Write(ErrOutput,#13,aFile.Path,': ',Percent,' %');
   fDownloadPercent:=Percent;
  end;
 end;
 result:=true;
end;

// Downloads the selected files of a Hugging Face model repository, by default into a folder named after it
procedure TPasLLMCLIInstance.DownloadRepository;
var Hub:TPasLLMHub;
    Files:TPasLLMHubFileDynamicArray;
    Patterns:TStringList;
    Index:TPasLLMInt32;
begin
 if length(fRepository)=0 then begin
  raise EArgumentException.Create('download requires a repository such as HuggingFaceTB/SmolLM2-135M');
 end;
 Hub:=TPasLLMHub.Create;
 try

  // Revision, folder and patterns from the command line, endpoint and token from the environment
  if length(fRevision)>0 then begin
   Hub.Revision:=fRevision;
  end;
  if length(fOutput)>0 then begin
   Hub.Directory:=fOutput;
  end else begin
   Hub.Directory:=TPasLLMUTF8String(StringReplace(string(fRepository),'/','--',[rfReplaceAll]));
  end;
  Patterns:=TStringList.Create;
  try
   Patterns.StrictDelimiter:=true;
   Patterns.Delimiter:=',';
   Patterns.DelimitedText:=string(fIncludes);
   for Index:=0 to Patterns.Count-1 do begin
    if length(Trim(Patterns[Index]))>0 then begin
     Hub.AddInclude(TPasLLMUTF8String(Trim(Patterns[Index])));
    end;
   end;
  finally
   FreeAndNil(Patterns);
  end;

  Hub.OnProgress:=DownloadProgress;
  Files:=Hub.Download(fRepository);
  WriteLn(length(Files),' files of ',fRepository,' in ',Hub.Directory);

 finally
  FreeAndNil(Hub);
 end;
end;

procedure TPasLLMCLIInstance.GenerateMedia;
type TImages=array of TPasLLMLanguageImage;
     TAudio=array of TPasLLMLanguageAudio;
var Images:TImages;
    Audio:TAudio;
    Kinds:TPasLLMUTF8StringDynamicArray;
    Argument:PArgument;
    Messages:TPasJSONItemArray;
    Tokens:TPasLLMInt32DynamicArray;
    Logits:PPasLLMFloatArray;
    Index,Position,Generated,Token,Previous,ImageIndex,AudioIndex:TPasLLMInt32;
    Text,Tail:TPasLLMUTF8String;
begin

 if (fImageCount>0) and (fPasLLMModel.ImageToken<0) then begin
  raise EArgumentException.Create('The selected model does not support image input');
 end;
 if (fAudioCount>0) and (fPasLLMModel.AudioToken<0) then begin
  raise EArgumentException.Create('The selected model does not support audio input');
 end;
 // Preserve attachment order in the template while filling each modality's input array.
 SetLength(Kinds,length(fMedia));
 SetLength(Images,fImageCount);
 SetLength(Audio,fAudioCount);
 ImageIndex:=0;
 AudioIndex:=0;
 for Index:=0 to length(fMedia)-1 do begin
  Argument:=@fMedia[Index];
  Kinds[Index]:=Argument^.Name;
  if Argument^.Name='image' then begin
   Images[ImageIndex]:=PasLLMReadImage(string(Argument^.Value));
   inc(ImageIndex);
  end else begin
   Audio[AudioIndex]:=PasLLMReadWAV(string(Argument^.Value));
   inc(AudioIndex);
  end;
 end;

 Messages:=PasLLMMediaMessages(Kinds,fPrompt,fSystemPrompt);
 try
  Tokens:=fPasLLMModel.Tokenizer.EncodeChat(Messages);
 finally
  FreeAndNil(Messages);
 end;
 if length(Tokens)=0 then begin
  raise EArgumentException.Create('The model chat template produced an empty media prompt');
 end;

 Logits:=fPasLLMModelInferenceInstance.ForwardMultimodal(Tokens,Images,Audio,0,Position);
 Images:=nil;
 Audio:=nil;

 Previous:=Tokens[high(Tokens)];
 Tail:='';
 Generated:=0;
 fPasLLMModelInferenceInstance.SamplerPenalties.Reset;
 repeat

  fPasLLMModelInferenceInstance.SamplerPenalties.Apply(Logits);
  Token:=fPasLLMModelInferenceInstance.SampleToken(Logits);
  if fPasLLMModel.Tokenizer.TokenContains(fPasLLMModel.Configuration.EndOfStreamToken,Token) then begin
   break;
  end;
  fPasLLMModelInferenceInstance.SamplerPenalties.Accept(Token);
  Text:=fPasLLMModel.Tokenizer.Decode(Tail,Previous,Token);
  Write(Text);
  Flush(Output);
  Tail:=Tail+Text;
  Tail:=copy(Tail,length(Tail)-63,64);
  Previous:=Token;

  inc(Generated);
  if ((fSteps>0) and (Generated>=fSteps)) or (Position>=fPasLLMModel.Configuration.MaximumSequenceLength) then begin
   break;
  end;
  Logits:=fPasLLMModelInferenceInstance.Forward(Token,Position,false);
  inc(Position);

 until false;
 WriteLn;

end;

procedure TPasLLMCLIInstance.Run;
var Stats:TPasLLMLanguagePlacementStats;
    Statistics:TPasLLMSpeculativeStatistics;
    Decoder:TPasLLMSpeculativeDecoder;
begin
 if fHelp then begin
  writeln('pasllmcli [chat|generate|study] --model=FILE_OR_HF_DIRECTORY [--prompt=TEXT] [--steps=N]');
  writeln('          [--backend=cpu|vulkan|metal] [--device-layers=all|half|N] [--vulkan-device=NAME]');
  writeln('          [--cpu-cores=default|physical] (physical requires Linux)');
  writeln('          [--cpu-activations=f32|q8_k] (default: q8_k)');
  writeln('          [--language-placement=layers|tiered] [--expert-cache-mib=N] [--dense-cache-mib=auto|N] [--mmproj=FILE]');
  writeln('          [--placement-stats]');
  writeln('          [--top-k=N] [--min-p=FLOAT]');
  writeln('  chat|generate [--speculative=off|auto|lookup|draft|mtp] [--draft-model=FILE] [--draft-max=N] [--draft-fixed]');
  writeln('       [--lookup-ngram=N] [--speculative-stats]');
  writeln('       Speculative decoding, the drafts verified in one block, for every decoder; mtp for models with MTP layers.');
  writeln('  generate [--image=FILE] [--audio=FILE] [--prompt=TEXT]');
  writeln('           Repeat image and audio options in the desired prompt order.');
  writeln('pasllmcli download REPO [--revision=NAME] [--include=PATTERN,...] [--output=DIR]');
  writeln('          Downloads from a Hugging Face model repository, with the token from HF_TOKEN.');
  exit;
 end;

 if fMode=TMode.Download then begin
  DownloadRepository;
  exit;
 end;

 fPasLLMInstance:=TPasLLM.Create(fOptions.AcquireWorkerPool(fOwnedWorkerPool));
 try
  fOptions.Apply(fPasLLMInstance);

  if fContextSize=0 then begin
   fContextSize:=High(TPasLLMInt32);
  end;

  fPasLLMModel:=TPasLLMModel.Create(fPasLLMInstance,fModel,fContextSize);
  try

   fPasLLMModel.Configuration.PenaltyLastN:=fPenaltyLastN;
   fPasLLMModel.Configuration.PenaltyRepeat:=fPenaltyRepeat;
   fPasLLMModel.Configuration.PenaltyFrequency:=fPenaltyFrequency;
   fPasLLMModel.Configuration.PenaltyPresence:=fPenaltyPresence;

   fPasLLMModelInferenceInstance:=TPasLLMModelInferenceInstance.Create(fPasLLMModel,fSeed);
   try

    fPasLLMModelInferenceInstance.Temperature:=fTemperature;
    fPasLLMModelInferenceInstance.TopP:=fTopP;
    fPasLLMModelInferenceInstance.TopK:=fTopK;
    fPasLLMModelInferenceInstance.MinP:=fMinP;

    // Speculative decoding, the draft model is loaded on its first use
    fPasLLMModelInferenceInstance.SpeculativeMode:=fSpeculativeMode;
    fPasLLMModelInferenceInstance.SpeculativeMaximumDraft:=fDraftMaximum;
    fPasLLMModelInferenceInstance.SpeculativeAdaptive:=fDraftAdaptive;
    fPasLLMModelInferenceInstance.SpeculativeNGramSize:=fLookupNGram;
    if length(fDraftModel)>0 then begin
     fPasLLMModelInferenceInstance.SpeculativeDraftModelFile:=ModelFile(fDraftModel);
    end;

    case fMode of
     TMode.Chat:begin

      fChatSession:=fPasLLMModelInferenceInstance.CreateChatSession;
      try
       fChatSession.OnInput:=DefaultOnInput;
       fChatSession.ToolsEnabled:=fTools;
       if fChatSession.ToolsEnabled then begin
        LoadToolConfiguration;
        fChatSession.TavilyKey:=fTavilyKey;
        fChatSession.AddDefaultTools;
       end;
       fChatSession.State:=TPasLLMModelInferenceInstance.TChatSession.TState.UserInput;
       if length(fSystemPrompt)>0 then begin
        fChatSession.SetSystemPrompt(fSystemPrompt);
        fChatSession.State:=TPasLLMModelInferenceInstance.TChatSession.TState.Initial;
       end;
       if fQuitAfterPrompt and (length(fPrompt)>0) then begin
        fChatSession.OnSideTurn:=DefaultOnSideTurn;
       end;
       fChatSession.Run;
      finally
       FreeAndNil(fChatSession);
      end;

     end;
     TMode.Generate:begin
      if (length(fPrompt)=0) and (length(fMedia)=0) then begin
       ReadLn(fPrompt);
      end;
      fPrompt:=Trim(fPrompt);
      if length(fMedia)>0 then begin
       GenerateMedia;
      end else if length(fPrompt)>0 then begin
       fPasLLMModelInferenceInstance.Generate(fPrompt,fSteps);
      end;
     end;
     TMode.Study:begin
      fPath:=Trim(fPath);
      if length(fPath)>0 then begin
       fPasLLMModelInferenceInstance.Study(fPath,fSteps);
      end;
     end;
     else begin
      raise Exception.Create('Invalid mode');
     end;
    end;

    if fSpeculativeStatistics then begin
     Statistics:=fPasLLMModelInferenceInstance.SpeculativeStatistics;
     WriteLn(ErrOutput,'Speculative decoding: ',Statistics.Rounds,' rounds, ',Statistics.Drafted,' drafted, ',
                       Statistics.Accepted,' accepted, ',Statistics.Emitted,' emitted tokens, ',Statistics.Plain,
                       ' single steps, ',Statistics.Probes,' probes');
     Decoder:=fPasLLMModelInferenceInstance.SpeculativeDecoder;
     if assigned(Decoder) then begin
      WriteLn(ErrOutput,'Speculative depth: ',Decoder.Depth,', acceptance rate ',Decoder.AcceptanceRate:0:3,
                        ', expected gain ',Decoder.ExpectedGain:0:3);
     end;
    end;

    if fPlacementStats then begin
     Stats:=fPasLLMModelInferenceInstance.LanguagePlacementStats;
     WriteLn(ErrOutput,'Language projections: CPU ',Stats.CPUProjections,', GPU ',Stats.GPUProjections);
     WriteLn(ErrOutput,'Expert tiles: ',Stats.ExpertHits,' hits, ',Stats.ExpertMisses,' misses, ',Stats.ExpertBytes,' retained bytes');
     WriteLn(ErrOutput,'Dense device tiles: ',Stats.DenseHits,' hits, ',Stats.DenseBytes,' retained bytes');
     if Stats.ExpertBankBytes>0 then begin
      WriteLn(ErrOutput,'Packed expert banks: ',Stats.ExpertBankBytes,' bytes within the dense cache, ',Stats.ExpertBankBatches,' device-routed batches');
     end;
    end;

   finally
    FreeAndNil(fPasLLMModelInferenceInstance);
   end;

  finally
   FreeAndNil(fPasLLMModel);
  end;

 finally
  FreeAndNil(fPasLLMInstance);
 end;
end;

var PasLLMCLIInstance:TPasLLMCLIInstance;
begin

 PasLLMCLIInstance:=TPasLLMCLIInstance.Create;
 try
  PasLLMCLIInstance.Run;
 finally
  FreeAndNil(PasLLMCLIInstance);
 end;

end.
