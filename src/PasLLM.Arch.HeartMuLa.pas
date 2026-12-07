(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                         Version see PasLLM.Version.inc                     *
 ******************************************************************************
 *                                   License                                  *
 *============================================================================*
 *                                                                            *
 * It is dual-licensed under the terms of the AGPL 3.0 license and            *
 * a commercial license for proprietary use. See the license.txt file in the  *
 * project root for details.                                                  *
 *                                                                            *
 ******************************************************************************
 *                               AGPL 3.0 license                             *
 *============================================================================*
 *                                                                            *
 * PasLLM - A LLM interference engine                                         *
 * Copyright (C) 2025-2025, Benjamin Rosseaux (benjamin@rosseaux.com)         *
 *                                                                            *
 *  This program is free software: you can redistribute it and/or modify      *
 *  it under the terms of the GNU Affero General Public License as published  *
 *  by the Free Software Foundation, either version 3 of the License, or      *
 *  (at your option) any later version.                                       *
 *                                                                            *
 *  This program is distributed in the hope that it will be useful,           *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of            *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             *
 *  GNU Affero General Public License for more details.                       *
 *                                                                            *
 *  You should have received a copy of the GNU Affero General Public License  *
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.    *
 *                                                                            *
 ******************************************************************************
 *                              Commercial license                            *
 *============================================================================*
 *                                                                            *
 * Contact the author (benjamin@rosseaux.com) for details, as it is custom    *
 * for every use case.                                                        *
 *                                                                            *
 ******************************************************************************
 *                  General guidelines for code contributors                  *
 *============================================================================*
 *                                                                            *
 * 1. Make sure you are legally allowed to make a contribution under the same *
 *    license(s).                                                             *
 * 2. The license headers goes at the top of each source file, with           *
 *    appropriate copyright notice.                                           *
 * 3. After a pull request, check the status of your pull request on          *
      http://github.com/BeRo1985/PasLLM                                       *
 * 4. Write code, which is compatible with Delphi >=11.2 and FreePascal       *
 *    >= 3.3.1                                                                *
 * 5. Don't use Delphi-only, FreePascal-only or Lazarus-only libraries/units, *
 *    but if needed, make it out-ifdef-able.                                  *
 * 6. No use of third-party libraries/units as possible, but if needed, make  *
 *    it out-ifdef-able.                                                      *
 * 7. Try to use const when possible.                                         *
 * 8. Make sure to comment out writeln, used while debugging.                 *
 * 9. Make sure the code compiles on 32-bit and 64-bit platforms (x86-32,     *
 *    x86-64, ARM, ARM64, etc.).                                              *
 * 10. Make sure the code runs on platforms with weak and strong memory       *
 *     models without any issues.                                             *
 *                                                                            *
 ******************************************************************************)
unit PasLLM.Arch.HeartMuLa;
{$i PasLLM.inc}

interface

uses Classes,PasMP,PasLLM.Types,PasLLM.SafeTensors,PasLLM.Backend.GPU,PasLLM.Arch.ACEStep.LM.Grammar,PasLLM.Arch.ACEStep.Condition,
     PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Arch.HeartMuLa.Transformer,PasLLM.Arch.HeartMuLa.Depth,
     PasLLM.Arch.MuLaCover.Symbolic,PasLLM.Arch.MuLaCover.Adapter;

type TPasLLMHeartModel=(HeartMuLa,MuLaCover);
     TPasLLMHeartPrompt=record
      Text:TPasLLMInt32DynamicArray;
      Style:TPasLLMUTF8String;
      QwenIndex:TPasLLMInt32;
      MuQIndex:TPasLLMInt32;
     end;

     // Looks up the backbone's shared text and audio inputs in the selected song checkpoint.
     TPasLLMHeartEmbeddings=class
      private
       fText:TPasLLMSafeTensorsTensor;
       fAudio:TPasLLMSafeTensorsTensor;
       fUnconditional:TPasLLMFloatDynamicArray;
       fMuQBias:TPasLLMFloatDynamicArray;
       fQwenBias:TPasLLMFloatDynamicArray;
       fQwenWeight:TPasLLMFloatDynamicArray;
      public
       // The caller retains the checkpoint for the lifetime of this reader.
       constructor Create(const aModel:TPasLLMHeartModel;const aCheckpoint:TPasLLMSafeTensorsCheckpoint);
       function Prefix(const aPrompt:TPasLLMHeartPrompt;const aStyle:TPasLLMFloatDynamicArray;
                       const aUnconditional:boolean):TPasLLMFloatDynamicArray;
       function Audio(const aCodes:TPasLLMInt32DynamicArray):TPasLLMFloatDynamicArray;
     end;

     TPasLLMHeartProgress=procedure(const aFrames,aLimit:TPasLLMInt32) of object;

     { TPasLLMHeartSong }
     TPasLLMHeartSong=class
      private
       fOps:TPasLLMCondLayers;
       fStack:TPasLLMHeartStack;
       fDepth:TPasLLMHeartFrameDecoder;
       fEmbeddings:TPasLLMHeartEmbeddings;
       fModel:TPasLLMHeartModel;
       fCheckpoint:TPasLLMSafeTensorsCheckpoint;
       fOnPromptProgress:TPasLLMCountProgress;
       function Frames(const aPrompt:TPasLLMHeartPrompt;const aStyle:TPasLLMFloatDynamicArray;
                       const aAdapter:TPasLLMMuLaCoverAdapter;const aMaxFrames:TPasLLMInt32;const aGuidance:TPasLLMFloat;
                       const aChoose:TPasLLMHeartChooseCode;const aProgress:TPasLLMHeartProgress):TPasLLMInt32DynamicArray;
      public
       constructor Create(const aCheckpoint:TPasLLMSafeTensorsCheckpoint;const aPool:TPasMP;
                          const aModel:TPasLLMHeartModel=TPasLLMHeartModel.HeartMuLa;const aBackend:TPasLLMBackendGPU=nil;
                          const aLoadProgress:TPasLLMCountProgress=nil);
       destructor Destroy; override;
       property OnPromptProgress:TPasLLMCountProgress read fOnPromptProgress write fOnPromptProgress;
       // Zero frames uses the model's default maximum and stops at its end token.
       function Generate(const aPrompt:TPasLLMHeartPrompt;const aMaxFrames:TPasLLMInt32;
                         const aGuidance:TPasLLMFloat;const aChoose:TPasLLMHeartChooseCode=nil;
                         const aProgress:TPasLLMHeartProgress=nil):TPasLLMInt32DynamicArray;
       function GenerateCover(const aPrompt:TPasLLMHeartPrompt;const aStyle:TPasLLMFloatDynamicArray;
                              const aScore:TPasLLMMuLaCoverCondition;const aMaxFrames:TPasLLMInt32;const aGuidance:TPasLLMFloat;
                              const aChoose:TPasLLMHeartChooseCode=nil;const aProgress:TPasLLMHeartProgress=nil):TPasLLMInt32DynamicArray;
     end;

     TPasLLMMuLaCoverStyleEncoder=class(TPasLLMACEStepTransformer)
      private
       fVocabulary:TPasLLMBPEVocabulary;
       fEmbeddings:TFileStream;
      public
       // Takes ownership of the supplied execution layers.
       constructor Create(const aDirectory:string;const aLayers:TPasLLMCondLayers);
       destructor Destroy; override;
       function Encode(const aStyle:TPasLLMUTF8String):TPasLLMFloatDynamicArray;
     end;

function PasLLMHeartFrameLimit(const aModel:TPasLLMHeartModel;const aPromptLength,aMaxFrames:TPasLLMInt32):TPasLLMInt32;
function PasLLMHeartPrompt(const aModel:TPasLLMHeartModel;const aVocabulary:TPasLLMBPEVocabulary;
                           const aTags,aLyrics:TPasLLMUTF8String):TPasLLMHeartPrompt;

implementation

uses SysUtils,Math,PasLLM.Music.Input,PasLLM.Backend,PasLLM.Arch.HTDemucs.Matrix,PasLLM.Arch.ACEStep.Condition.GPU;

constructor TPasLLMHeartEmbeddings.Create(const aModel:TPasLLMHeartModel;const aCheckpoint:TPasLLMSafeTensorsCheckpoint);

 function Parameter(const aName:string;const aShape:array of TPasLLMInt32):TPasLLMSafeTensorsTensor;
 var Index:TPasLLMInt32;
 begin

  result:=aCheckpoint.Find(aName);
  if (not assigned(result)) or (length(result.Shape)<>length(aShape)) then begin
   raise EReadError.Create('Missing or incompatible HeartMuLa parameter '+aName);
  end;

  for Index:=0 to high(aShape) do begin
   if result.Shape[Index]<>aShape[Index] then begin
    raise EReadError.Create('Invalid HeartMuLa shape for '+aName);
   end;
  end;

 end;

begin

 inherited Create;

 fText:=Parameter('text_embeddings.weight',[128256,3072]);
 fAudio:=Parameter('audio_embeddings.weight',[8*8197,3072]);
 fUnconditional:=Parameter('unconditional_text_embedding.weight',[1,3072]).ReadAsFloats;

 // The published text/MIDI pipelines feed a zero MuQ vector, leaving its learned bias.
 fMuQBias:=Parameter('muq_linear.bias',[3072]).ReadAsFloats;
 if aModel=TPasLLMHeartModel.MuLaCover then begin
  fQwenBias:=Parameter('qwen_linear.bias',[3072]).ReadAsFloats;
  fQwenWeight:=Parameter('qwen_linear.weight',[3072,1024]).ReadAsFloats;
 end;

end;

function TPasLLMHeartEmbeddings.Prefix(const aPrompt:TPasLLMHeartPrompt;const aStyle:TPasLLMFloatDynamicArray;
                                       const aUnconditional:boolean):TPasLLMFloatDynamicArray;
var Row,Column,Token:TPasLLMInt32;
    Values:TPasLLMFloatDynamicArray;
begin

 if (length(aPrompt.Text)=0) or (length(aPrompt.Text)>=8192) or
    (aPrompt.MuQIndex<0) or (aPrompt.MuQIndex>=length(aPrompt.Text)) then begin
  raise EArgumentException.Create('Invalid HeartMuLa prompt shape');
 end;

 if length(fQwenWeight)>0 then begin
  if (aPrompt.QwenIndex<0) or (aPrompt.QwenIndex>=length(aPrompt.Text)) or
     (aPrompt.QwenIndex=aPrompt.MuQIndex) or (length(aStyle)<>1024) then begin
   raise EArgumentException.Create('Invalid MuLaCover style input');
  end;
 end else if (aPrompt.QwenIndex<>-1) or (length(aStyle)<>0) then begin
  raise EArgumentException.Create('Unexpected Qwen style input for HeartMuLa');
 end;

 result:=nil;
 SetLength(result,length(aPrompt.Text)*3072);
 for Row:=0 to length(aPrompt.Text)-1 do begin

  Token:=aPrompt.Text[Row];
  if (Token<0) or (Token>=128256) then begin
   raise EArgumentOutOfRangeException.Create('HeartMuLa text ID outside embedding table');
  end;

  // The unconditional CFG branch replaces every prefix row, including both continuous inputs.
  if aUnconditional then begin
   Values:=fUnconditional;
  end else if Row=aPrompt.MuQIndex then begin
   Values:=fMuQBias;
  end else if Row=aPrompt.QwenIndex then begin
   Values:=copy(fQwenBias);
   HTDemucsMultiply(1,3072,1024,@aStyle[0],1024,@fQwenWeight[0],1024,@Values[0],3072,false,true);
   for Column:=0 to 3071 do begin
    Values[Column]:=Values[Column]+fQwenBias[Column];
   end;
  end else begin
   Values:=fText.ReadAsFloats(TPasLLMInt64(Token)*3072,3072);
  end;

  Move(Values[0],result[Row*3072],3072*SizeOf(TPasLLMFloat));

 end;

end;

function TPasLLMHeartEmbeddings.Audio(const aCodes:TPasLLMInt32DynamicArray):TPasLLMFloatDynamicArray;
var Book,Column,Token:TPasLLMInt32;
    Values:TPasLLMFloatDynamicArray;
begin

 if length(aCodes)<>8 then begin
  raise EArgumentException.Create('HeartMuLa needs eight indices per audio frame');
 end;

 result:=nil;
 SetLength(result,3072);
 for Book:=0 to 7 do begin

  Token:=aCodes[Book];
  if (Token<0) or (Token>=8197) then begin
   raise EArgumentOutOfRangeException.Create('HeartMuLa audio ID outside embedding table');
  end;

  Values:=fAudio.ReadAsFloats(TPasLLMInt64((Book*8197)+Token)*3072,3072);
  for Column:=0 to 3071 do begin
   result[Column]:=result[Column]+Values[Column];
  end;

 end;

end;

{ TPasLLMHeartSong }

constructor TPasLLMHeartSong.Create(const aCheckpoint:TPasLLMSafeTensorsCheckpoint;const aPool:TPasMP;
                                    const aModel:TPasLLMHeartModel;const aBackend:TPasLLMBackendGPU;const aLoadProgress:TPasLLMCountProgress);
begin

 inherited Create;

 if assigned(aBackend) then begin
  fOps:=TPasLLMCondLayersGPU.Create(aBackend,aPool);
 end else begin
  fOps:=TPasLLMCondLayers.Create(aPool);
 end;
 fModel:=aModel;
 fCheckpoint:=aCheckpoint;
 fEmbeddings:=TPasLLMHeartEmbeddings.Create(aModel,aCheckpoint);
 fStack:=TPasLLMHeartStack.Create(aCheckpoint,'backbone.',TPasLLMHeartStackKind.Song,fOps,aLoadProgress);
 fDepth:=TPasLLMHeartFrameDecoder.Create(aCheckpoint,aPool,aBackend);

end;

destructor TPasLLMHeartSong.Destroy;
begin
 FreeAndNil(fDepth);
 FreeAndNil(fStack);
 FreeAndNil(fEmbeddings);
 FreeAndNil(fOps);
 inherited Destroy;
end;

function TPasLLMHeartSong.Generate(const aPrompt:TPasLLMHeartPrompt;const aMaxFrames:TPasLLMInt32;
                                   const aGuidance:TPasLLMFloat;const aChoose:TPasLLMHeartChooseCode;
                                   const aProgress:TPasLLMHeartProgress):TPasLLMInt32DynamicArray;
begin
 if fModel<>TPasLLMHeartModel.HeartMuLa then begin
  raise EArgumentException.Create('MuLaCover requires a score');
 end;
 result:=Frames(aPrompt,nil,nil,aMaxFrames,aGuidance,aChoose,aProgress);
end;

function TPasLLMHeartSong.GenerateCover(const aPrompt:TPasLLMHeartPrompt;const aStyle:TPasLLMFloatDynamicArray;
                                        const aScore:TPasLLMMuLaCoverCondition;const aMaxFrames:TPasLLMInt32;const aGuidance:TPasLLMFloat;
                                        const aChoose:TPasLLMHeartChooseCode;const aProgress:TPasLLMHeartProgress):TPasLLMInt32DynamicArray;
var Adapter:TPasLLMMuLaCoverAdapter;
begin

 if fModel<>TPasLLMHeartModel.MuLaCover then begin
  raise EArgumentException.Create('A symbolic score requires the MuLaCover checkpoint');
 end;

 Adapter:=TPasLLMMuLaCoverAdapter.Create(fCheckpoint,fOps,aScore,aStyle,aGuidance>1.0);
 try
  result:=Frames(aPrompt,aStyle,Adapter,aMaxFrames,aGuidance,aChoose,aProgress);
 finally
  FreeAndNil(Adapter);
 end;

end;

function PasLLMHeartFrameLimit(const aModel:TPasLLMHeartModel;const aPromptLength,aMaxFrames:TPasLLMInt32):TPasLLMInt32;
begin

 if (aPromptLength<1) or (aPromptLength>=8192) or (aMaxFrames<0) then begin
  raise EArgumentException.Create('Invalid HeartMuLa context length or frame limit');
 end;

 result:=aMaxFrames;
 if result=0 then begin
  if aModel=TPasLLMHeartModel.MuLaCover then begin
   result:=300000 div 80;
  end else begin
   result:=120000 div 80;
  end;
 end;
 result:=min(result,8192-aPromptLength);

end;

function TPasLLMHeartSong.Frames(const aPrompt:TPasLLMHeartPrompt;const aStyle:TPasLLMFloatDynamicArray;
                                 const aAdapter:TPasLLMMuLaCoverAdapter;const aMaxFrames:TPasLLMInt32;const aGuidance:TPasLLMFloat;
                                 const aChoose:TPasLLMHeartChooseCode;const aProgress:TPasLLMHeartProgress):TPasLLMInt32DynamicArray;
const Width=3072;
var Caches:array[0..1] of TPasLLMHeartCache;
    DeviceBuffers:TPasLLMHeartDeviceBuffers;
    States:array[0..1] of TPasLLMFloatDynamicArray;
    Input,Hidden:TPasLLMFloatDynamicArray;
    Codes:TPasLLMInt32DynamicArray;
    Count,Limit,Branches,Branch,Book:TPasLLMInt32;
    Ended:boolean;
    BeforeLayer,AfterLayer:TPasLLMHeartConditionLayer;
begin

 if (not (aGuidance>=1.0)) or IsInfinite(aGuidance) then begin
  raise EArgumentException.Create('Invalid HeartMuLa song request');
 end;

 Limit:=PasLLMHeartFrameLimit(fModel,length(aPrompt.Text),aMaxFrames);
 Branches:=1+ord(aGuidance>1.0);
 States[1]:=nil;
 BeforeLayer:=nil;
 AfterLayer:=nil;
 if assigned(aAdapter) then begin
  BeforeLayer:=aAdapter.ApplyStyle;
  AfterLayer:=aAdapter.ApplyScore;
 end;

 DeviceBuffers:=nil;
 if fOps is TPasLLMCondLayersGPU then begin
  DeviceBuffers:=TPasLLMHeartDeviceBuffers.Create(true);
 end;

 try
  // Prefill each branch once. Subsequent frames append only their new audio embedding.
  for Branch:=0 to Branches-1 do begin
   Caches[Branch]:=Default(TPasLLMHeartCache);
   Caches[Branch].DeviceBuffers:=DeviceBuffers;
   Input:=fEmbeddings.Prefix(aPrompt,aStyle,Branch=1);
   Hidden:=fStack.Evaluate(Input,Caches[Branch],BeforeLayer,AfterLayer,Branch,nil,fOnPromptProgress,Branches);
   States[Branch]:=copy(Hidden,length(Hidden)-Width,Width);
  end;

  result:=nil;
  SetLength(result,Limit*8);
  Count:=0;
  while Count<Limit do begin

   Codes:=fDepth.Frame(States[0],States[1],aGuidance,aChoose);
   Ended:=false;
   for Book:=0 to 7 do begin
    if Codes[Book]>=8193 then begin
     Ended:=true;
     break;
    end;
   end;
   if Ended then begin
    break;
   end;

   // Discard an entire terminal frame and keep the padding ID out of HeartCodec.
   for Book:=0 to 7 do begin
    if Codes[Book]=8192 then begin
     raise EReadError.Create('HeartMuLa generated an audio padding token');
    end;
   end;
   Move(Codes[0],result[Count*8],8*SizeOf(TPasLLMInt32));
   inc(Count);
   if assigned(aProgress) then begin
    aProgress(Count,Limit);
   end;

   if Count<Limit then begin
    Input:=fEmbeddings.Audio(Codes);
    for Branch:=0 to Branches-1 do begin
     States[Branch]:=fStack.Evaluate(Input,Caches[Branch],BeforeLayer,AfterLayer,Branch);
    end;
   end;

  end;

  SetLength(result,Count*8);
 finally
  FreeAndNil(DeviceBuffers);
 end;

end;

constructor TPasLLMMuLaCoverStyleEncoder.Create(const aDirectory:string;const aLayers:TPasLLMCondLayers);
var Tensor:TPasLLMSafeTensorsTensor;
begin

 inherited Create(aDirectory,aLayers,nil,TPasLLMOffload.AllLayers);

 fVocabulary:=TPasLLMBPEVocabulary.Create(IncludeTrailingPathDelimiter(aDirectory)+'tokenizer.json',151669);
 Tensor:=EncoderFile.Find('embed_tokens.weight');
 if not assigned(Tensor) then begin
  raise EReadError.Create('Missing MuLaCover Qwen3 token embeddings');
 end;

 fEmbeddings:=TFileStream.Create(Tensor.SafeTensors.FileName,fmOpenRead or fmShareDenyWrite);

end;

destructor TPasLLMMuLaCoverStyleEncoder.Destroy;
begin
 FreeAndNil(fEmbeddings);
 FreeAndNil(fVocabulary);
 inherited Destroy;
end;

function TPasLLMMuLaCoverStyleEncoder.Encode(const aStyle:TPasLLMUTF8String):TPasLLMFloatDynamicArray;
const Width=1024;
var IDs:TPasLLMInt32DynamicArray;
    States:TPasLLMFloatDynamicArray;
    Index,Last:TPasLLMSizeInt;
    Norm:TPasLLMDouble;
begin

 result:=nil;
 SetLength(result,Width);
 if aStyle='' then begin
  exit;
 end;

 ModelLock.Acquire;
 try
  IDs:=MuLaCoverStyleTokens(fVocabulary,aStyle);
  States:=Embeddings(EncoderFile,fEmbeddings,IDs);
  States:=Stack(EncoderFile,'','',States,Width,28,nil,true,nil);
 finally
  ModelLock.Release;
 end;

 // The appended end token sees the entire style through causal attention.
 Last:=length(States)-Width;
 Norm:=0.0;
 for Index:=0 to Width-1 do begin
  Norm:=Norm+sqr(TPasLLMDouble(States[Last+Index]));
 end;

 Norm:=1.0/max(sqrt(Norm),1e-12);
 for Index:=0 to Width-1 do begin
  result[Index]:=States[Last+Index]*Norm;
 end;

end;

function PasLLMHeartPrompt(const aModel:TPasLLMHeartModel;const aVocabulary:TPasLLMBPEVocabulary;
                           const aTags,aLyrics:TPasLLMUTF8String):TPasLLMHeartPrompt;
const Context=8192;
      BOS=128000;
      EOS=128001;
var Tags,Lyrics:TPasLLMUTF8String;
    TagIDs,LyricIDs:TPasLLMInt32DynamicArray;

 function Wrapped(const aText:TPasLLMUTF8String):TPasLLMInt32DynamicArray;
 begin

  // The HeartMuLa postprocessor always supplies BOS, even for a literal BOS in the input.
  result:=Concat([BOS],HeartTextTokens(aVocabulary,aText,Context));
  if result[high(result)]<>EOS then begin
   result:=Concat(result,[EOS]);
  end;

 end;

begin

 Tags:=MusicLower(aTags,aModel=TPasLLMHeartModel.MuLaCover);
 Lyrics:=MusicLower(aLyrics,false);
 result.QwenIndex:=-1;
 result.Style:='';

 if aModel=TPasLLMHeartModel.HeartMuLa then begin

  if copy(Tags,1,5)<>'<tag>' then begin
   Tags:='<tag>'+Tags;
  end;
  if copy(Tags,length(Tags)-5,6)<>'</tag>' then begin
   Tags:=Tags+'</tag>';
  end;

  TagIDs:=Wrapped(Tags);
  LyricIDs:=Wrapped(Lyrics);
  result.MuQIndex:=length(TagIDs);
  result.Text:=Concat(TagIDs,[0],LyricIDs);

 end else begin

  if MusicLower(aLyrics,true)='' then begin
   raise EArgumentException.Create('MuLaCover requires nonempty lyrics');
  end;
  if (copy(Tags,1,5)='<tag>') and (copy(Tags,length(Tags)-5,6)='</tag>') then begin
   Tags:=MusicLower(copy(Tags,6,length(Tags)-11),true);
  end;

  TagIDs:=Concat([128021],HeartTextTokens(aVocabulary,Tags,Context),[128022]);
  LyricIDs:=Concat([BOS],HeartTextTokens(aVocabulary,Lyrics,Context),[EOS]);

  result.Style:=Tags;
  result.QwenIndex:=length(TagIDs)+1;
  result.MuQIndex:=length(TagIDs)+4;
  result.Text:=Concat(TagIDs,[128025,0,128026,128023,0,128024],LyricIDs);

 end;

 if length(result.Text)>=Context then begin
  raise EArgumentException.Create('HeartMuLa prompt leaves no room for an audio frame');
 end;

end;

end.
