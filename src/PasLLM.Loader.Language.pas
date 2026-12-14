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
unit PasLLM.Loader.Language;
{$i PasLLM.inc}

interface

uses Classes,SysUtils,SyncObjs,PasJSON,PasLLM.Types,PasLLM.SafeTensors,PasLLM.Loader.GGUF,
     PasLLM.Loader.LanguageTypes,PasLLM.Arch.Language;

type TPasLLMLanguageFile=class
      private
       fConfig:TPasJSONItemObject;
       fCheckpoint:TPasLLMSafeTensorsCheckpoint;
       fShards:array of TPasLLMGGUF;
       fProjector:TPasLLMGGUF;
       fLock:TCriticalSection;
       fDirectory,fArchitecture,fTemplate:string;
       fTokenizerDirectory:string;
       function FindTensor(const aName:string):TPasLLMGGUFTensor;
       function GetHeader:TPasLLMGGUF;
       procedure LoadShards(const aPath:string);
       procedure LoadConfig;
       procedure OpenProjector(const aPath:string);
      public
       class function Open(const aPath:string;const aProjector:string=''):TPasLLMLanguageFile; static;
       destructor Destroy; override;
       function NewWeights:TPasLLMLanguageWeights;
       procedure PrepareVerification(const aWeights:TPasLLMLanguageWeights;const aMaximumRows:TPasLLMInt32);
       property Config:TPasJSONItemObject read fConfig;
       property Architecture:string read fArchitecture;
       property Directory:string read fDirectory;
       property TokenizerDirectory:string read fTokenizerDirectory;
       property ChatTemplate:string read fTemplate;
       property Header:TPasLLMGGUF read GetHeader;
     end;

function PasLLMIsQwen4(const aArchitecture:string):boolean;

implementation

uses Math,PasLLM.Loader.QwenLayout,PasLLM.Loader.QwenConfig,PasLLM.Loader.InklingConfig,PasLLM.Loader.LFM3Config,
     PasLLM.Loader.Ministral,PasLLM.Loader.Gemma4Config,PasLLM.Backend.GPU;

const PackedVectorTypes=[TPasLLMGGMLType.Q4_K,TPasLLMGGMLType.Q5_K,TPasLLMGGMLType.Q6_K,TPasLLMGGMLType.Q8_0,
                         TPasLLMGGMLType.NVFP4,TPasLLMGGMLType.BF16,TPasLLMGGMLType.IQ4_XS,TPasLLMGGMLType.Q3_K,
                         TPasLLMGGMLType.IQ3_S,TPasLLMGGMLType.F32];

type TFileWeights=class(TPasLLMLanguageWeights)
      private
       fFile:TPasLLMLanguageFile;
       function FindHF(const aName:string):TPasLLMSafeTensorsTensor;
       function HF(const aName:string):TPasLLMSafeTensorsTensor;
       function SplitExperts(const aName:string;out aPrefix:string;out aGate:boolean;out aShape:TPasLLMSafeTensorsShape):boolean;
       function ReadHF(const aTensor:TPasLLMSafeTensorsTensor;const aFirst,aCount:Int64):TPasLLMFloatDynamicArray;
       function ReadExperts(const aPrefix:string;const aGate:boolean;const aShape:TPasLLMSafeTensorsShape;
                            const aFirst,aCount:Int64):TPasLLMFloatDynamicArray;
      protected
       function Layout(const aName:string):TPasLLMGGUFLayout; override;
       function PackedSource(const aName:string;out aLock:TCriticalSection):TPasLLMGGUFTensor; override;
       function MappedBF16(const aName:string):pointer; override;
      public
       constructor CreateView(const aFile:TPasLLMLanguageFile);
       procedure EnableMappedBF16; override;
       function TryPackedVector(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aRows,aExpert:TPasLLMInt32;
                                const aSoftCap:TPasLLMFloat;out aOutput:TPasLLMFloatDynamicArray):boolean; override;
       function TryPackedRows(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth,aRows:TPasLLMInt32;
                              out aOutput:TPasLLMFloatDynamicArray):boolean; override;
       function Has(const aName:string):boolean; override;
       function Shape(const aName:string):TPasLLMSafeTensorsShape; override;
       function DataType(const aName:string):string; override;
       function Slice(const aName:string;const aFirst,aCount:TPasLLMInt64):TPasLLMFloatDynamicArray; override;
       function ReadInt64(const aName:string):TPasLLMSafeTensorsShape; override;
     end;

procedure TPasLLMLanguageFile.PrepareVerification(const aWeights:TPasLLMLanguageWeights;const aMaximumRows:TPasLLMInt32);
var Shard,Index,Count:TPasLLMInt32;
    BlockBytes:TPasLLMInt32DynamicArray;
    Prepared:set of TPasLLMGGMLType;
    Tensor:TPasLLMGGUFTensor;
    Device:TPasLLMBackendGPU;
    Context:TPasLLMGPUContext;
begin

 // The specialization depends only on the block length and encoding. Read tensor descriptors across all shards.
 Prepared:=[];
 BlockBytes:=nil;
 Context:=nil;
 for Shard:=0 to high(fShards) do begin
  for Index:=0 to fShards[Shard].Count-1 do begin
   Tensor:=fShards[Shard][Index];
   if (Tensor.CountDimensions<2) or (not (Tensor.GGMLType in PackedVectorTypes)) or (Tensor.GGMLType in Prepared) then begin
    continue;
   end;
   Device:=aWeights.DeviceForLayer(string(Tensor.Name));
   if not assigned(Device) then begin
    continue;
   end;

   Count:=length(BlockBytes);
   SetLength(BlockBytes,Count+1);
   BlockBytes[Count]:=TPasLLMGGUF.GGMLTypeSize(Tensor.GGMLType);
   Context:=Device.GPUContext;
   include(Prepared,Tensor.GGMLType);

  end;
 end;

 if assigned(Context) then begin
  Context.PrepareShortKernels(aMaximumRows,BlockBytes,true);
 end;

end;

function ReadObject(const aPath:string):TPasJSONItemObject;
var Stream:TFileStream;
    Item:TPasJSONItem;
begin

 Stream:=TFileStream.Create(aPath,fmOpenRead or fmShareDenyWrite);
 try
  Item:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  if not (Item is TPasJSONItemObject) then begin
   Item.Free;
   raise EReadError.Create('Expected a JSON object in '+aPath);
  end;
  result:=TPasJSONItemObject(Item);
 finally
  Stream.Free;
 end;

end;

function PasLLMIsQwen4(const aArchitecture:string):boolean;
begin
 result:=(aArchitecture='qwen4') or (aArchitecture='qwen4_moe');
end;

function Supported(const aName:string):boolean;
begin
 result:=(aName='qwen3_5') or (aName='qwen3_5_moe') or (aName='qwen4_exp') or PasLLMIsQwen4(aName) or (aName='inkling2_loop') or
         (aName='lfm3') or (aName='gemma4') or (aName='mistral3');
end;

function TPasLLMLanguageFile.GetHeader:TPasLLMGGUF;
begin
 if length(fShards)>0 then begin
  result:=fShards[0];
 end else begin
  result:=nil;
 end;
end;

procedure TPasLLMLanguageFile.LoadShards(const aPath:string);
var Index,Count,Number:integer;
    Suffix,Prefix,FileName:string;
    Total:Int64;
begin

 Count:=Header.GetInteger('split.count',1);
 if (Count<1) or (Count>99999) then begin
  raise EReadError.Create('Invalid GGUF shard count');
 end;
 if Count=1 then begin
  exit;
 end;

 Number:=Header.GetInteger('split.no',-1)+1;
 Suffix:=Format('-%.5d-of-%.5d.gguf',[Number,Count]);
 if not SameText(copy(aPath,length(aPath)-length(Suffix)+1,MaxInt),Suffix) then begin
  raise EReadError.Create('Expected GGUF shard suffix '+Suffix);
 end;

 Prefix:=copy(aPath,1,length(aPath)-length(Suffix));
 SetLength(fShards,Count);
 if (Number<1) or (Number>Count) then begin
  raise EReadError.Create('Invalid GGUF shard index');
 end;

 if Number<>1 then begin
  fShards[Number-1]:=fShards[0];
  fShards[0]:=nil;
 end;
 Total:=0;
 for Index:=0 to Count-1 do begin
  if not assigned(fShards[Index]) then begin
   FileName:=Prefix+Format('-%.5d-of-%.5d.gguf',[Index+1,Count]);
   fShards[Index]:=TPasLLMGGUF.Create;
   fShards[Index].LoadFromFile(FileName);
  end;
  if (fShards[Index].GetInteger('split.no',-1)<>Index) or
     (fShards[Index].GetInteger('split.count',0)<>Count) then begin
   raise EReadError.Create('Mismatched GGUF shards for '+aPath);
  end;
  inc(Total,fShards[Index].Count);
 end;

 if Header.GetInteger('split.tensors.count',Total)<>Total then begin
  raise EReadError.Create('Incomplete GGUF shard set for '+aPath);
 end;

end;

procedure TPasLLMLanguageFile.OpenProjector(const aPath:string);
var Path,Expected,Prefix:string;
    Width:Int64;

 function SingleProjector(const aDirectory:string):string;
 var Search:TSearchRec;
 begin

  result:='';
  if FindFirst(aDirectory+'mmproj*.gguf',faAnyFile,Search)=0 then begin
   try
    result:=aDirectory+Search.Name;
    if FindNext(Search)=0 then begin
     result:='';
    end;
   finally
    FindClose(Search);
   end;
  end;

 end;

begin

 Path:=aPath;
 if Path='' then begin
  Path:=SingleProjector(fDirectory);
  if (Path='') and (length(fShards)>1) then begin
   Path:=SingleProjector(ExtractFilePath(ExcludeTrailingPathDelimiter(fDirectory)));
  end;
 end;

 if Path<>'' then begin
  fProjector:=TPasLLMGGUF.Create;
  fProjector.LoadFromFile(Path);
  if fArchitecture='inkling2_loop' then begin
   Expected:='inkling2v';
  end else if fArchitecture='mistral3' then begin
   Expected:='pixtral';
  end else if fArchitecture='gemma4' then begin
   Expected:='gemma4v';
  end else begin
   Expected:='qwen3vl_merger';
  end;
  Prefix:=Header.GetString('general.architecture')+'.';
  Width:=Header.GetInteger(Prefix+'embedding_length',0);
  if (fProjector.GetString('clip.vision.projector_type',fProjector.GetString('clip.projector_type'))<>Expected) or
     (fProjector.GetInteger('clip.vision.projection_dim',Width)<>Width) then begin
   FreeAndNil(fProjector);
   if aPath<>'' then begin
    raise EReadError.Create('Incompatible vision projector '+Path);
   end;
  end;
 end;

end;

procedure TPasLLMLanguageFile.LoadConfig;
var ConfigText:TPasJSONItemObject;
    Prefix:string;
    Tokens:TPasLLMGGUFValue;

 procedure Number(const aField,aKey:string;const aDefault:Int64=0);
 var Value:TPasLLMGGUFValue;
     N:Int64;
 begin

  N:=aDefault;
  Value:=Header.FindValue(Prefix+aKey);
  if assigned(Value) then begin
   if Value.ValueType=TPasLLMGGUFValueType.Arr then begin
    N:=Value.IntegerItems[0];
   end else begin
    N:=Value.AsInteger;
   end;
  end;
  ConfigText.Add(aField,TPasJSONItemNumber.Create(N));

 end;

begin

 Prefix:=Header.GetString('general.architecture')+'.';
 fConfig:=TPasJSONItemObject.Create;
 fConfig.Add('model_type',TPasJSONItemString.Create(fArchitecture));
 ConfigText:=TPasJSONItemObject.Create;
 fConfig.Add('text_config',ConfigText);

 Tokens:=Header.FindValue('tokenizer.ggml.tokens');
 if not assigned(Tokens) then begin
  raise EReadError.Create('Missing GGUF vocabulary');
 end;
 Number('vocab_size','vocab_size',Tokens.Count);
 Number('hidden_size','embedding_length');
 ConfigText.Add('num_hidden_layers',TPasJSONItemNumber.Create(Header.GetInteger(Prefix+'block_count')-
                Header.GetInteger(Prefix+'nextn_predict_layers')));
 Number('intermediate_size','feed_forward_length');
 Number('num_attention_heads','attention.head_count');
 Number('num_key_value_heads','attention.head_count_kv');
 Number('head_dim','attention.key_length');
 Number('max_position_embeddings','context_length');
 ConfigText.Add('rms_norm_eps',TPasJSONItemNumber.Create(Header.GetFloat(Prefix+'attention.layer_norm_rms_epsilon',1e-6)));
 fConfig.Add('eos_token_id',TPasJSONItemNumber.Create(Header.GetInteger('tokenizer.ggml.eos_token_id',-1)));
 fTemplate:=Header.GetString('tokenizer.chat_template');

 if fArchitecture='inkling2_loop' then begin
  InklingGGUFConfig(Header,fProjector,fConfig,ConfigText);
 end else if fArchitecture='lfm3' then begin
  LFM3GGUFConfig(Header,ConfigText);
 end else if fArchitecture='mistral3' then begin
  MinistralGGUFConfig(Header,fProjector,fConfig,ConfigText);
 end else if fArchitecture='gemma4' then begin
  Gemma4GGUFConfig(Header,fProjector,fConfig,ConfigText);
 end else begin
  QwenGGUFConfig(Header,fProjector,fConfig,ConfigText);
 end;

end;

class function TPasLLMLanguageFile.Open(const aPath:string;const aProjector:string):TPasLLMLanguageFile;
var Source:TPasLLMLanguageFile;
    Temp:TPasJSONItemObject;
    Path,Weights:string;
    Stream:TFileStream;
begin

 result:=nil;
 Source:=TPasLLMLanguageFile.Create;
 try
  Source.fLock:=TCriticalSection.Create;
  Path:=ExpandFileName(aPath);
  if DirectoryExists(Path) then begin
   Source.fDirectory:=IncludeTrailingPathDelimiter(Path);
  end else begin
   Source.fDirectory:=ExtractFilePath(Path);
  end;

  if SameText(ExtractFileExt(Path),'.gguf') then begin

   SetLength(Source.fShards,1);
   Source.fShards[0]:=TPasLLMGGUF.Create;
   Source.Header.LoadFromFile(Path);
   // The primary header carries the tokenizer and expert count even if later shards repeat the architecture.
   Source.fArchitecture:=Source.Header.GetString('general.architecture');
   if ((Source.fArchitecture='') or (Source.fArchitecture='qwen4exp')) and (Source.Header.GetInteger('split.no',0)>0) then begin
    Source.LoadShards(Path);
    Source.fArchitecture:=Source.Header.GetString('general.architecture');
   end;
   if Source.fArchitecture='qwen35' then begin
    Source.fArchitecture:='qwen3_5';
   end else if Source.fArchitecture='qwen35moe' then begin
    Source.fArchitecture:='qwen3_5_moe';
   end else if Source.fArchitecture='qwen4exp' then begin

    // The released family shares the preview's tensor layout and identifies its tokenizer separately.
    if Source.Header.GetInteger('qwen4exp.expert_count',0)=0 then begin
     Source.fArchitecture:='qwen4';
    end else if Source.Header.GetString('tokenizer.ggml.pre')='qwen4' then begin
     Source.fArchitecture:='qwen4_moe';
    end else begin
     Source.fArchitecture:='qwen4_exp';
    end;

   end;
   if not Supported(Source.fArchitecture) then begin
    exit;
   end;
   if length(Source.fShards)=1 then begin
    Source.LoadShards(Path);
   end;

   Source.OpenProjector(aProjector);
   Source.LoadConfig;

  end else begin

   if not (DirectoryExists(Path) or SameText(ExtractFileName(Path),'config.json') or
           SameText(ExtractFileExt(Path),'.safetensors') or SameText(ExtractFileName(Path),'model.safetensors.index.json')) then begin
    exit;
   end;
   if not FileExists(Source.fDirectory+'config.json') then begin
    exit;
   end;
   Source.fConfig:=ReadObject(Source.fDirectory+'config.json');
   Source.fArchitecture:=TPasJSON.GetString(Source.fConfig.Properties['model_type'],'');
   if (Source.fArchitecture='qwen4_text') or (Source.fArchitecture='qwen4_moe_text') then begin

    // Standalone language exports carry the decoder configuration at the top level.
    SetLength(Source.fArchitecture,length(Source.fArchitecture)-length('_text'));
    Temp:=Source.fConfig;
    Source.fConfig:=TPasJSONItemObject.Create;
    Source.fConfig.Add('text_config',Temp);
    Source.fConfig.Add('model_type',TPasJSONItemString.Create(Source.fArchitecture));
    if assigned(Temp.Properties['quantization_config']) then begin
     Source.fConfig.Add('quantization_config',Temp.Properties['quantization_config'].Clone);
    end;

   end;
   if not Supported(Source.fArchitecture) then begin
    exit;
   end;
   if Source.fArchitecture='mistral3' then begin
    Temp:=Source.fConfig.Properties['text_config'] as TPasJSONItemObject;
    if (not assigned(Temp)) or (TPasJSON.GetString(Temp.Properties['model_type'])<>'ministral3') then begin
     exit;
    end;
   end else if Source.fArchitecture='gemma4' then begin
    Gemma4Validate(Source.fConfig);
   end;

   Weights:=Path;
   if SameText(ExtractFileName(Path),'config.json') or FileExists(Source.fDirectory+'model.safetensors.index.json') then begin
    Weights:=Source.fDirectory;
   end;
   Source.fCheckpoint:=TPasLLMSafeTensorsCheckpoint.Create(Weights);
   if FileExists(Source.fDirectory+'preprocessor_config.json') then begin
    Source.fConfig.Add('processor_config',ReadObject(Source.fDirectory+'preprocessor_config.json'));
   end else if FileExists(Source.fDirectory+'processor_config.json') then begin
    Source.fConfig.Add('processor_config',ReadObject(Source.fDirectory+'processor_config.json'));
   end;
   if FileExists(Source.fDirectory+'generation_config.json') then begin
    Source.fConfig.Add('generation_config',ReadObject(Source.fDirectory+'generation_config.json'));
   end;

   // The Qwen4 release ships the portable BPE and Jinja files in a separate directory.
   Source.fTokenizerDirectory:=Source.fDirectory;
   if PasLLMIsQwen4(Source.fArchitecture) and (not FileExists(Source.fDirectory+'tokenizer.json')) and
      FileExists(Source.fDirectory+'tokenizer-compat'+PathDelim+'tokenizer.json') then begin
    Source.fTokenizerDirectory:=Source.fDirectory+'tokenizer-compat'+PathDelim;
   end;

   if FileExists(Source.fTokenizerDirectory+'chat_template.jinja') then begin
    Stream:=TFileStream.Create(Source.fTokenizerDirectory+'chat_template.jinja',fmOpenRead or fmShareDenyWrite);
    try
     SetLength(Source.fTemplate,Stream.Size);
     if Stream.Size>0 then begin
      Stream.ReadBuffer(Source.fTemplate[1],Stream.Size);
     end;
    finally
     Stream.Free;
    end;
   end else if FileExists(Source.fTokenizerDirectory+'tokenizer_config.json') then begin
    Temp:=ReadObject(Source.fTokenizerDirectory+'tokenizer_config.json');
    try
     Source.fTemplate:=TPasJSON.GetString(Temp.Properties['chat_template'],'');
    finally
     Temp.Free;
    end;
   end;

  end;

  result:=Source;
  Source:=nil;
 finally
  Source.Free;
 end;

end;

destructor TPasLLMLanguageFile.Destroy;
var Index:integer;
begin

 for Index:=0 to length(fShards)-1 do begin
  fShards[Index].Free;
 end;

 fProjector.Free;
 fConfig.Free;
 fCheckpoint.Free;
 fLock.Free;
 inherited Destroy;

end;

function TPasLLMLanguageFile.FindTensor(const aName:string):TPasLLMGGUFTensor;
var Index:integer;
begin

 for Index:=0 to length(fShards)-1 do begin
  result:=fShards[Index].Find(aName);
  if assigned(result) then begin
   exit;
  end;
 end;

 if assigned(fProjector) then begin
  result:=fProjector.Find(aName);
 end else begin
  result:=nil;
 end;

end;

function TPasLLMLanguageFile.NewWeights:TPasLLMLanguageWeights;
begin
 result:=TFileWeights.CreateView(self);
end;

constructor TFileWeights.CreateView(const aFile:TPasLLMLanguageFile);
begin

 inherited Create;
 fFile:=aFile;
 fGGUF:=assigned(fFile.Header);

end;

function TFileWeights.PackedSource(const aName:string;out aLock:TCriticalSection):TPasLLMGGUFTensor;
var Matrix:TPasLLMGGUFLayout;
begin

 aLock:=fFile.fLock;
 result:=fFile.FindTensor(aName);

 // Ministral names the same contiguous projection differently in HF and GGUF.
 if (not assigned(result)) and (fFile.Architecture='mistral3') then begin
  Matrix:=MinistralLayout(aName,fFile.Config,fFile.FindTensor);
  if assigned(Matrix.Tensor) and (Matrix.Tensor.CountDimensions=2) then begin
   result:=Matrix.Tensor;
  end;
 end;

end;

function TFileWeights.Layout(const aName:string):TPasLLMGGUFLayout;
var Axis:integer;
begin

 result:=Default(TPasLLMGGUFLayout);
 result.Tensor:=fFile.FindTensor(aName);
 if assigned(result.Tensor) then begin
  SetLength(result.Dims,result.Tensor.CountDimensions);
  for Axis:=0 to high(result.Dims) do begin
   result.Dims[Axis]:=result.Tensor.Dimensions[high(result.Dims)-Axis];
  end;
 end else if fFile.Architecture='mistral3' then begin
  result:=MinistralLayout(aName,fFile.Config,fFile.FindTensor);
 end else if (fFile.Architecture='qwen3_5') or (fFile.Architecture='qwen3_5_moe') or
             (fFile.Architecture='qwen4_exp') or PasLLMIsQwen4(fFile.Architecture) then begin
  result:=QwenLayout(aName,fFile.Config,fFile.FindTensor);
 end;

end;

function TFileWeights.FindHF(const aName:string):TPasLLMSafeTensorsTensor;
const Prefix='model.language_model.';
begin
 result:=fFile.fCheckpoint.Find(aName);
 // Qwen3_5Model exports the bare language module without the generation wrapper's model prefix.
 if (not assigned(result)) and (fFile.Architecture='qwen3_5') and (copy(aName,1,length(Prefix))=Prefix) then begin
  result:=fFile.fCheckpoint.Find(copy(aName,length('model.')+1,length(aName)));
 end;
end;

function TFileWeights.HF(const aName:string):TPasLLMSafeTensorsTensor;
begin
 result:=FindHF(aName);
 if not assigned(result) then begin
  raise EReadError.Create('Missing tensor '+aName);
 end;
end;

function TFileWeights.MappedBF16(const aName:string):pointer;
var Source:TPasLLMSafeTensorsTensor;
begin

 result:=nil;
 Source:=FindHF(aName);
 if assigned(Source) and (Source.DataType=TPasLLMSafeTensorsDataType.BF16) and
    (Source.CountElements=(Source.DataSize div SizeOf(TPasLLMUInt16))) and (not odd(Source.DataSize)) then begin
  result:=Source.MappedData;
 end;

end;

procedure TFileWeights.EnableMappedBF16;
begin

 if assigned(fFile.fCheckpoint) then begin
  fFile.fLock.Acquire;
  try
   if fFile.fCheckpoint.MapReadOnly then begin
    inherited EnableMappedBF16;
   end;
  finally
   fFile.fLock.Release;
  end;
 end;

end;

// Keep the matrix in physical GGUF order. Permuting one vector costs a fraction of permuting its weights.
function TFileWeights.TryPackedVector(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aRows,aExpert:TPasLLMInt32;
                                      const aSoftCap:TPasLLMFloat;out aOutput:TPasLLMFloatDynamicArray):boolean;
var Matrix:TPasLLMGGUFLayout;
    Input,Output:TPasLLMFloatDynamicArray;
    Width,Index,Physical,Span:TPasLLMInt64;
    BlockSize:TPasLLMInt32;
    CacheKey:string;
    PermuteInput,PermuteOutput:boolean;
begin

 result:=false;
 Matrix:=Layout(aName);
 Width:=length(aInput);
 if (not assigned(Matrix.Tensor)) or (length(Matrix.Dims)<>(2+ord(aExpert>=0))) or
    (Matrix.Transform<>TPasLLMGGUFTransform.Identity) or
    ((not (Matrix.Tensor.GGMLType in PackedVectorTypes)) and
     ((Matrix.Tensor.GGMLType<>TPasLLMGGMLType.MXFP4) or assigned(DeviceForLayer(aName)))) then begin
  exit;
 end;

 BlockSize:=TPasLLMGGUF.GGMLTypeBlockSize(Matrix.Tensor.GGMLType);
 if ((Width mod BlockSize)<>0) or ((Matrix.Base mod BlockSize)<>0) then begin
  exit;
 end;

 CacheKey:=aName;
 if aExpert>=0 then begin
  if Matrix.Order<>TPasLLMGGUFOrder.Plain then begin
   exit;
  end;

  inc(Matrix.Base,(Int64(aExpert)*aRows)*Width);
  CacheKey:=aName+'#'+IntToStr(aExpert);
 end;

 PermuteInput:=false;
 PermuteOutput:=false;
 case Matrix.Order of
  TPasLLMGGUFOrder.Plain:begin
  end;
  TPasLLMGGUFOrder.ValueHeads:begin
   PermuteInput:=Matrix.Period=Width;
   PermuteOutput:=(Matrix.Period=(Int64(aRows)*Width)) and ((Matrix.HeadSpan mod Width)=0) and ((Matrix.PrefixSpan mod Width)=0);
   if not (PermuteInput or PermuteOutput) then begin
    exit;
   end;
  end;
  else begin
   exit;
  end;
 end;

 if PermuteInput then begin
  SetLength(Input,Width);
  Index:=0;
  while Index<Width do begin
   QwenHeadSpan(Matrix,Index,Physical,Span);
   Move(aInput[Index],Input[Physical],Span*SizeOf(TPasLLMFloat));
   inc(Index,Span);
  end;
 end else begin
  Input:=aInput;
 end;

 if assigned(DeviceForLayer(aName)) then begin
  Output:=ProjectPackedGGUF(CacheKey,Input,aRows,Matrix.Tensor,Matrix.Base,Matrix.Order=TPasLLMGGUFOrder.ValueHeads,fFile.fLock,aSoftCap);
 end else if not TryHostRows(Matrix.Tensor,fFile.fLock,Input,Width,aRows,Matrix.Base,aSoftCap,Output) then begin
  exit;
 end;
 if PermuteOutput then begin
  SetLength(aOutput,aRows);
  Index:=0;
  while Index<aRows do begin
   QwenHeadSpan(Matrix,Index*Width,Physical,Span);
   Span:=Span div Width;
   Move(Output[Physical div Width],aOutput[Index],Span*SizeOf(TPasLLMFloat));
   inc(Index,Span);
  end;
 end else begin
  aOutput:=Output;
 end;

 result:=true;

end;

// The same physical GGUF matrix serves every position. Reorder activations using the scalar decoder's head layout.
function TFileWeights.TryPackedRows(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth,aRows:TPasLLMInt32;
                                    out aOutput:TPasLLMFloatDynamicArray):boolean;
var Matrix:TPasLLMGGUFLayout;
    Input,Output:TPasLLMFloatDynamicArray;
    Index,Physical,Span:TPasLLMInt64;
    Positions,Position:TPasLLMInt32;
    Base:TPasLLMSizeInt;
    PermuteInput,PermuteOutput,OnDevice:boolean;
begin

 result:=false;
 if (not fGGUF) or (aWidth<=0) or ((length(aInput) mod aWidth)<>0) then begin
  exit;
 end;
 Matrix:=Layout(aName);
 if (not assigned(Matrix.Tensor)) or (length(Matrix.Dims)<>2) or (Matrix.Transform<>TPasLLMGGUFTransform.Identity) then begin
  exit;
 end;

 PermuteInput:=false;
 PermuteOutput:=false;
 case Matrix.Order of
  TPasLLMGGUFOrder.Plain:begin
  end;
  TPasLLMGGUFOrder.ValueHeads:begin
   PermuteInput:=Matrix.Period=aWidth;
   PermuteOutput:=(Matrix.Period=(Int64(aRows)*aWidth)) and ((Matrix.HeadSpan mod aWidth)=0) and ((Matrix.PrefixSpan mod aWidth)=0);
   if not (PermuteInput or PermuteOutput) then begin
    exit;
   end;
  end;
  else begin
   exit;
  end;
 end;

 // Each input row enters in the physical order of the matrix columns.
 OnDevice:=assigned(DeviceForLayer(aName));
 if OnDevice and (not (PermuteInput or PermuteOutput)) then begin
  // The contiguous device projection has already been attempted.
  exit;
 end;

 Positions:=length(aInput) div aWidth;
 if PermuteInput then begin
  SetLength(Input,length(aInput));
  for Position:=0 to Positions-1 do begin
   Base:=TPasLLMSizeInt(Position)*aWidth;
   Index:=0;
   while Index<aWidth do begin
    QwenHeadSpan(Matrix,Index,Physical,Span);
    Move(aInput[Base+Index],Input[Base+Physical],Span*SizeOf(TPasLLMFloat));
    inc(Index,Span);
   end;
  end;
 end else begin
  Input:=aInput;
 end;

 if OnDevice then begin
  if not TryDeviceRows(aName,Input,aWidth,aRows,Output,true) then begin
   exit;
  end;
 end else if not TryHostRows(Matrix.Tensor,fFile.fLock,Input,aWidth,aRows,Matrix.Base,0.0,Output) then begin
  exit;
 end;

 // Each output row returns to the logical order of the checkpoint.
 if PermuteOutput then begin
  SetLength(aOutput,length(Output));
  for Position:=0 to Positions-1 do begin
   Base:=TPasLLMSizeInt(Position)*aRows;
   Index:=0;
   while Index<aRows do begin
    QwenHeadSpan(Matrix,Index*aWidth,Physical,Span);
    Span:=Span div aWidth;
    Move(Output[Base+(Physical div aWidth)],aOutput[Base+Index],Span*SizeOf(TPasLLMFloat));
    inc(Index,Span);
   end;
  end;
 end else begin
  aOutput:=Output;
 end;
 result:=true;

end;

function TFileWeights.Has(const aName:string):boolean;
var Prefix:string;
    Gate:boolean;
    Dims:TPasLLMSafeTensorsShape;
begin
 if fGGUF then begin
  result:=assigned(Layout(aName).Tensor);
 end else begin
  result:=assigned(FindHF(aName)) or SplitExperts(aName,Prefix,Gate,Dims);
 end;
end;

function TFileWeights.Shape(const aName:string):TPasLLMSafeTensorsShape;
var View:TPasLLMGGUFLayout;
    Tensor:TPasLLMSafeTensorsTensor;
    Prefix:string;
    Gate:boolean;
begin
 if fGGUF then begin
  View:=Layout(aName);
  if not assigned(View.Tensor) then begin
   raise EReadError.Create('Missing tensor '+aName);
  end;
  result:=View.Dims;
 end else begin
  Tensor:=FindHF(aName);
  if assigned(Tensor) then begin
   result:=Tensor.Shape;
  end else if not SplitExperts(aName,Prefix,Gate,result) then begin
   raise EReadError.Create('Missing tensor '+aName);
  end;
 end;
end;

function TFileWeights.DataType(const aName:string):string;
var View:TPasLLMGGUFLayout;
    Tensor:TPasLLMSafeTensorsTensor;
    Dims:TPasLLMSafeTensorsShape;
    Prefix:string;
    Gate:boolean;
begin
 if fGGUF then begin
  View:=Layout(aName);
  if not assigned(View.Tensor) then begin
   raise EReadError.Create('Missing tensor '+aName);
  end;
  result:=View.Tensor.TypeName;
 end else begin
  Tensor:=FindHF(aName);
  if assigned(Tensor) then begin
   result:=Tensor.DataTypeName;
  end else if SplitExperts(aName,Prefix,Gate,Dims) then begin
   if Gate then begin
    result:=HF(Prefix+'0.gate_proj.weight').DataTypeName;
   end else begin
    result:=HF(Prefix+'0.down_proj.weight').DataTypeName;
   end;
  end else begin
   raise EReadError.Create('Missing tensor '+aName);
  end;
 end;
end;

// The Qwen MoE FP8 releases store each expert and its gate/up projections as separate matrices.
function TFileWeights.SplitExperts(const aName:string;out aPrefix:string;out aGate:boolean;out aShape:TPasLLMSafeTensorsShape):boolean;
const ExpertGroup='.mlp.experts.';
var Text:TPasJSONItemObject;
    Tensor:TPasLLMSafeTensorsTensor;
    Offset,Count:integer;
    Projection:string;
begin

 result:=false;
 aShape:=nil;
 if (fFile.Architecture<>'qwen4_exp') and (fFile.Architecture<>'qwen4_moe') and (fFile.Architecture<>'qwen3_5_moe') then begin
  exit;
 end;
 Offset:=pos(ExpertGroup,aName);
 if Offset=0 then begin
  exit;
 end;
 aPrefix:=copy(aName,1,(Offset+length(ExpertGroup))-1);
 Projection:=copy(aName,length(aPrefix)+1,length(aName));
 aGate:=Projection='gate_up_proj';
 if aGate then begin
  Tensor:=fFile.fCheckpoint.Find(aPrefix+'0.gate_proj.weight');
 end else if Projection='down_proj' then begin
  Tensor:=fFile.fCheckpoint.Find(aPrefix+'0.down_proj.weight');
 end else begin
  exit;
 end;
 if not assigned(Tensor) then begin
  exit;
 end;

 Text:=fFile.Config.Properties['text_config'] as TPasJSONItemObject;
 if not assigned(Text) then begin
  raise EReadError.Create('Missing split expert configuration for '+aName);
 end;
 Count:=TPasJSON.GetInt64(Text.Properties['num_experts'],0);
 if (Count<1) or (length(Tensor.Shape)<>2) or (Tensor.Shape[0]<1) or (Tensor.Shape[1]<1) or
    (Tensor.Shape[0]>(high(Int64) div (ord(aGate)+1))) then begin
  raise EReadError.Create('Invalid split expert layout for '+aName);
 end;
 SetLength(aShape,3);
 aShape[0]:=Count;
 aShape[1]:=Tensor.Shape[0]*(ord(aGate)+1);
 aShape[2]:=Tensor.Shape[1];
 result:=true;

end;

function TFileWeights.ReadHF(const aTensor:TPasLLMSafeTensorsTensor;const aFirst,aCount:Int64):TPasLLMFloatDynamicArray;
var Config:TPasJSONItemObject;
    Block:TPasJSONItemArray;
    Scale:TPasLLMSafeTensorsTensor;
    Scales:TPasLLMFloatDynamicArray;
    Rank,Axis,BlockRows,BlockCols,Marker:integer;
    Rows,Cols,ScaleRows,ScaleCols,FirstScaleRow,LastScaleRow,At,Row,Col,Limit,ScaleIndex:Int64;
    Index:TPasLLMSizeInt;
    Factor:TPasLLMFloat;

 function ScaleRow(const aRow:Int64):Int64;
 begin
  result:=((aRow div Rows)*ScaleRows)+((aRow mod Rows) div BlockRows);
 end;

begin

 result:=aTensor.ReadAsFloats(aFirst,aCount);
 if (aTensor.DataType<>TPasLLMSafeTensorsDataType.F8_E4M3) or (fFile.Architecture='inkling2_loop') then begin
  exit;
 end;

 // Flash's n-gram table has one scale shared by 128 files. The PLE applies it after looking up its rows.
 Scale:=fFile.fCheckpoint.Find(aTensor.Name+'_scale_inv');
 if not assigned(Scale) then begin
  Marker:=pos('.ple_embedding.ngram_embedding',aTensor.Name);
  if (Marker>0) and assigned(fFile.fCheckpoint.Find(copy(aTensor.Name,1,(Marker+length('.ple_embedding.ngram_embedding'))-1)+'.weight_scale')) then begin
   exit;
  end;
  raise EReadError.Create('Missing FP8 weight scale for '+aTensor.Name);
 end;
 // Ministral stores a scalar dequantization factor for each FP8 matrix.
 if (fFile.Architecture='mistral3') and (Scale.CountElements=1) then begin
  Scales:=Scale.ReadAsFloats(0,1);
  Factor:=Scales[0];
  for Index:=0 to length(result)-1 do begin
   result[Index]:=result[Index]*Factor;
  end;
  exit;
 end;
 Config:=fFile.Config.Properties['quantization_config'] as TPasJSONItemObject;
 if (not assigned(Config)) or (TPasJSON.GetString(Config.Properties['quant_method'],'')<>'fp8') then begin
  raise EReadError.Create('Expected fine-grained FP8 configuration for '+aTensor.Name);
 end;
 Block:=Config.Properties['weight_block_size'] as TPasJSONItemArray;
 if (not assigned(Block)) or (Block.Count<>2) then begin
  raise EReadError.Create('Missing FP8 block dimensions for '+aTensor.Name);
 end;
 BlockRows:=TPasJSON.GetInt64(Block.Items[0],0);
 BlockCols:=TPasJSON.GetInt64(Block.Items[1],0);
 Rank:=length(aTensor.Shape);
 if (BlockRows<=0) or (BlockCols<=0) or (Rank<2) or (Rank>3) or (length(Scale.Shape)<>Rank) or
    (not (Scale.DataType in [TPasLLMSafeTensorsDataType.F16,TPasLLMSafeTensorsDataType.BF16,TPasLLMSafeTensorsDataType.F32])) then begin
  raise EReadError.Create('Unsupported FP8 scale layout for '+aTensor.Name);
 end;
 Rows:=aTensor.Shape[Rank-2];
 Cols:=aTensor.Shape[Rank-1];
 if (Rows<=0) or (Cols<=0) then begin
  raise EReadError.Create('Empty FP8 matrix '+aTensor.Name);
 end;
 ScaleRows:=1+((Rows-1) div BlockRows);
 ScaleCols:=1+((Cols-1) div BlockCols);
 if (Scale.Shape[Rank-2]<>ScaleRows) or (Scale.Shape[Rank-1]<>ScaleCols) then begin
  raise EReadError.Create('Incorrect FP8 scale grid for '+aTensor.Name);
 end;
 for Axis:=0 to Rank-3 do begin
  if aTensor.Shape[Axis]<>Scale.Shape[Axis] then begin
   raise EReadError.Create('Incorrect FP8 expert count for '+aTensor.Name);
  end;
 end;
 if length(result)=0 then begin
  exit;
 end;

 // Read only the scale rows touched by this slice. The last block on either axis may be partial.
 FirstScaleRow:=ScaleRow(aFirst div Cols);
 LastScaleRow:=ScaleRow(((aFirst+aCount)-1) div Cols);
 Scales:=Scale.ReadAsFloats(FirstScaleRow*ScaleCols,((LastScaleRow-FirstScaleRow)+1)*ScaleCols);
 Index:=0;
 while Index<length(result) do begin
  At:=aFirst+Index;
  Row:=At div Cols;
  Col:=At mod Cols;
  ScaleIndex:=((ScaleRow(Row)-FirstScaleRow)*ScaleCols)+(Col div BlockCols);
  Factor:=Scales[ScaleIndex];
  Limit:=Index+min(Int64(length(result)-Index),min(Cols-Col,BlockCols-(Col mod BlockCols)));
  while Index<Limit do begin
   result[Index]:=result[Index]*Factor;
   inc(Index);
  end;
 end;

end;

function TFileWeights.ReadExperts(const aPrefix:string;const aGate:boolean;const aShape:TPasLLMSafeTensorsShape;
                                  const aFirst,aCount:Int64):TPasLLMFloatDynamicArray;
var Rows,Cols,Total,PerExpert,PerPart,At,Offset,Count:Int64;
    Index:TPasLLMSizeInt;
    Name:string;
    Part:TPasLLMSafeTensorsTensor;
    Values:TPasLLMFloatDynamicArray;
begin

 Rows:=aShape[1];
 Cols:=aShape[2];
 if (Rows>(high(Int64) div Cols)) or ((Rows*Cols)>(high(Int64) div aShape[0])) then begin
  raise ERangeError.Create('Split expert tensor too large');
 end;
 PerExpert:=Rows*Cols;
 PerPart:=PerExpert div (ord(aGate)+1);
 Total:=aShape[0]*PerExpert;
 if (aFirst<0) or (aFirst>Total) or (aCount<0) or (aCount>(Total-aFirst)) or
    (aCount>(high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat))) then begin
  raise ERangeError.Create('Invalid split expert slice');
 end;

 result:=nil;
 SetLength(result,aCount);
 Index:=0;
 while Index<length(result) do begin
  At:=aFirst+Index;
  Name:=aPrefix+IntToStr(At div PerExpert);
  if not aGate then begin
   Name:=Name+'.down_proj.weight';
  end else if (At mod PerExpert)<PerPart then begin
   Name:=Name+'.gate_proj.weight';
  end else begin
   Name:=Name+'.up_proj.weight';
  end;
  Part:=HF(Name);
  if (length(Part.Shape)<>2) or (Part.Shape[0]<>(Rows div (ord(aGate)+1))) or (Part.Shape[1]<>Cols) then begin
   raise EReadError.Create('Inconsistent split expert dimensions for '+Name);
  end;

  Offset:=At mod PerPart;
  Count:=min(Int64(length(result)-Index),PerPart-Offset);
  Values:=ReadHF(Part,Offset,Count);
  Move(Values[0],result[Index],Count*SizeOf(TPasLLMFloat));
  inc(Index,Count);
 end;

end;

function TFileWeights.Slice(const aName:string;const aFirst,aCount:TPasLLMInt64):TPasLLMFloatDynamicArray;
var View:TPasLLMGGUFLayout;
    Tensor:TPasLLMSafeTensorsTensor;
    Dims:TPasLLMSafeTensorsShape;
    Prefix:string;
    Gate:boolean;
begin

 fFile.fLock.Acquire;
 try
  if fGGUF then begin
   View:=Layout(aName);
   if not assigned(View.Tensor) then begin
    raise EReadError.Create('Missing tensor '+aName);
   end;
   result:=QwenSlice(View,aFirst,aCount);
  end else begin
   Tensor:=FindHF(aName);
   if assigned(Tensor) then begin
    result:=ReadHF(Tensor,aFirst,aCount);
   end else if SplitExperts(aName,Prefix,Gate,Dims) then begin
    result:=ReadExperts(Prefix,Gate,Dims,aFirst,aCount);
   end else begin
    raise EReadError.Create('Missing tensor '+aName);
   end;
  end;
 finally
  fFile.fLock.Release;
 end;

end;

function TFileWeights.ReadInt64(const aName:string):TPasLLMSafeTensorsShape;
var Tensor:TPasLLMSafeTensorsTensor;
    View:TPasLLMGGUFLayout;
    Bytes:Int64;
begin

 if not SameText(DataType(aName),'I64') then begin
  raise EReadError.Create('Expected I64 tensor '+aName);
 end;

 fFile.fLock.Acquire;
 try
  if fGGUF then begin
   View:=Layout(aName);
   Bytes:=View.Tensor.DataSize;
  end else begin
   Tensor:=HF(aName);
   Bytes:=Tensor.DataSize;
  end;
  if (Bytes<0) or (UInt64(Bytes)>UInt64(High(TPasLLMSizeInt))) then begin
   raise ERangeError.Create('Integer tensor exceeds addressable memory');
  end;
  result:=nil;
  SetLength(result,Bytes div SizeOf(Int64));
  if Bytes>0 then begin
   if fGGUF then begin
    View.Tensor.ReadData(@result[0]);
   end else begin
    Tensor.ReadData(@result[0]);
   end;
  end;
 finally
  fFile.fLock.Release;
 end;

end;

end.
