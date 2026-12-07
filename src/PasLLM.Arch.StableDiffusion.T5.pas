(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                        Version 2025-10-11-13-19-0000                       *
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
unit PasLLM.Arch.StableDiffusion.T5;
{$i PasLLM.inc}

interface

uses PasMP,PasLLM.Types,PasLLM.Backend.GPU,PasLLM.Arch.StableDiffusion.Layers,PasLLM.Arch.StableDiffusion.Unigram;

type { TPasLLMStableDiffusionT5 }
     TPasLLMStableDiffusionT5=class(TPasLLMStableDiffusionLayers)
      private
       // Names the feature map of the base class here, as Delphi does not resolve nested types of an ancestor
       type TFeatureMap=TPasLLMStableDiffusionLayers.TFeatureMap;
      private
       fWidth:TPasLLMInt32;
       fDepth:TPasLLMInt32;
       fHeads:TPasLLMInt32;
       fHeadWidth:TPasLLMInt32;
       fIntermediate:TPasLLMInt32;
       fBuckets:TPasLLMInt32;
       fMaxDistance:TPasLLMInt32;
       fVocabulary:TPasLLMInt32;
       fEpsilon:TPasLLMFloat;
       fTokenizer:TPasLLMStableDiffusionUnigram;
       function NormalizeRows(const aInput:TFeatureMap;const aName:string):TFeatureMap;
       function RelativeBias(const aLength:TPasLLMInt32):TPasLLMFloatDynamicArray;
      public
       constructor Create(const aDirectory,aTokenizer:string;const aPool:TPasMP=nil;const aBackend:TPasLLMBackendGPU=nil;
                          const aOriginalFile:string='');
       destructor Destroy; override;
       function Encode(const aPrompt:TPasLLMUTF8String;const aLength:TPasLLMInt32):TPasLLMFloatDynamicArray;
       property Width:TPasLLMInt32 read fWidth;
     end;

implementation

uses Classes,SysUtils,Math,PasJSON,PasLLM.SafeTensors,PasLLM.Arch.Gemma4.Layers;

constructor TPasLLMStableDiffusionT5.Create(const aDirectory,aTokenizer:string;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU;
                                           const aOriginalFile:string);
var Stream:TFileStream;
    Root:TPasJSONItem;
    Config:TPasJSONItemObject;

 function Count(const aKey:string;const aDefault:TPasLLMInt32=0):TPasLLMInt32;
 var Value:TPasLLMInt64;
 begin
  Value:=TPasJSON.GetInt64(Config.Properties[aKey],aDefault);
  if (Value<=0) or (Value>(high(TPasLLMInt32) div 4)) then begin
   raise EConvertError.Create('Invalid T5 encoder '+aKey);
  end;
  result:=Value;
 end;

begin

 inherited Create;

 // The bundled T5-XXL encoder can store unscaled E4M3FN parameters.
 fAllowFloat8Weights:=true;

 Stream:=TFileStream.Create(IncludeTrailingPathDelimiter(aDirectory)+'config.json',fmOpenRead or fmShareDenyWrite);
 try
  Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Config:=Root as TPasJSONItemObject;
   if (TPasJSON.GetString(Config.Properties['model_type'])<>'t5') or
      (TPasJSON.GetString(Config.Properties['feed_forward_proj'])<>'gated-gelu') then begin
    raise EConvertError.Create('Expected a gated GELU T5 encoder');
   end;

   fWidth:=Count('d_model');
   fDepth:=Count('num_layers');
   fHeads:=Count('num_heads');
   fHeadWidth:=Count('d_kv');
   fIntermediate:=Count('d_ff');
   fEpsilon:=TPasJSON.GetNumber(Config.Properties['layer_norm_epsilon'],1.0e-6);
   fBuckets:=Count('relative_attention_num_buckets',32);
   fMaxDistance:=Count('relative_attention_max_distance',128);
   fVocabulary:=Count('vocab_size');
   if (fBuckets<4) or ((fBuckets mod 4)<>0) or (fMaxDistance<=(fBuckets div 4)) or (fEpsilon<=0.0) then begin
    raise EConvertError.Create('Invalid T5 normalization or position buckets');
   end;
  finally
   Root.Free;
  end;
 finally
  Stream.Free;
 end;

 if aOriginalFile<>'' then begin
  OpenOriginal(aOriginalFile,'sd3_t5');
 end else begin
  OpenWeights(aDirectory,'model');
 end;
 CreateLayers(aPool,aBackend);
 fTokenizer:=TPasLLMStableDiffusionUnigram.Create(aTokenizer);

end;

destructor TPasLLMStableDiffusionT5.Destroy;
begin

 FreeAndNil(fTokenizer);

 inherited Destroy;

end;

function TPasLLMStableDiffusionT5.NormalizeRows(const aInput:TFeatureMap;const aName:string):TFeatureMap;
var Weights:TPasLLMFloatDynamicArray;
    Row,Column,Offset:TPasLLMInt32;
    Squares,Inverse:TPasLLMDouble;
begin

 result.Width:=aInput.Width;
 result.Height:=aInput.Height;
 result.Channels:=aInput.Channels;
 SetLength(result.Values,length(aInput.Values));
 Weights:=Parameter(aName+'.weight',[aInput.Channels]);

 for Row:=0 to (aInput.Width*aInput.Height)-1 do begin
  Offset:=Row*aInput.Channels;
  Squares:=0.0;
  for Column:=0 to aInput.Channels-1 do begin
   Squares:=Squares+sqr(TPasLLMDouble(aInput.Values[Offset+Column]));
  end;
  Inverse:=1.0/sqrt((Squares/aInput.Channels)+fEpsilon);

  for Column:=0 to aInput.Channels-1 do begin
   result.Values[Offset+Column]:=(aInput.Values[Offset+Column]*Inverse)*Weights[Column];
  end;
 end;

end;

function TPasLLMStableDiffusionT5.RelativeBias(const aLength:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Table:TPasLLMFloatDynamicArray;
    Row,Column,Head,Bucket,Exact,Half,Distance:TPasLLMInt32;
    Denominator:TPasLLMDouble;
begin

 Table:=Parameter('encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight',[fBuckets,fHeads]);
 result:=nil;
 SetLength(result,ElementCount(aLength,aLength,fHeads));
 Half:=fBuckets div 2;
 Exact:=Half div 2;
 Denominator:=ln(fMaxDistance/TPasLLMDouble(Exact));

 // Small distances have exact buckets. Each direction has its own logarithmic large-distance bins.
 for Row:=0 to aLength-1 do begin
  for Column:=0 to aLength-1 do begin
   Distance:=abs(Column-Row);
   if Distance<Exact then begin
    Bucket:=Distance;
   end else begin
    Bucket:=min(Half-1,Exact+trunc((ln(Distance/TPasLLMDouble(Exact))/Denominator)*(Half-Exact)));
   end;
   if Column>Row then begin
    inc(Bucket,Half);
   end;

   for Head:=0 to fHeads-1 do begin
    result[(((Head*aLength)+Row)*aLength)+Column]:=Table[(Bucket*fHeads)+Head];
   end;
  end;
 end;

end;

function TPasLLMStableDiffusionT5.Encode(const aPrompt:TPasLLMUTF8String;const aLength:TPasLLMInt32):TPasLLMFloatDynamicArray;
var IDs:TPasLLMInt32DynamicArray;
    Bias,RowValues:TPasLLMFloatDynamicArray;
    Table:TPasLLMSafeTensorsTensor;
    Hidden,Norm,Query,Key,Value,Active,Gate,Branch:TFeatureMap;
    Row,Layer,Index,AttentionWidth:TPasLLMInt32;
    Prefix,Group:string;
begin

 if (aLength<1) or (aLength>512) then begin
  raise EArgumentException.Create('The SD3 T5 text length must be between 1 and 512');
 end;
 IDs:=fTokenizer.Encode(aPrompt,aLength);
 Table:=FindWeight('shared.weight');
 if not assigned(Table) then begin
  Table:=FindWeight('encoder.embed_tokens.weight');
 end;
 if (not assigned(Table)) or (length(Table.Shape)<>2) or (Table.Shape[0]<>fVocabulary) or (Table.Shape[1]<>fWidth) then begin
  raise EConvertError.Create('Invalid T5 embedding table');
 end;

 Hidden.Width:=aLength;
 Hidden.Height:=1;
 Hidden.Channels:=fWidth;
 SetLength(Hidden.Values,ElementCount(aLength,1,fWidth));
 for Row:=0 to high(IDs) do begin
  if (IDs[Row]<0) or (IDs[Row]>=fVocabulary) then begin
   raise EArgumentException.Create('T5 token outside embedding table');
  end;
  RowValues:=Table.ReadAsFloats(TPasLLMInt64(IDs[Row])*fWidth,fWidth);
  Move(RowValues[0],Hidden.Values[Row*fWidth],fWidth*SizeOf(TPasLLMFloat));
 end;

 // Diffusers passes all padded positions to T5 without an attention mask.
 Bias:=RelativeBias(aLength);
 AttentionWidth:=ElementCount(fHeads,fHeadWidth,1);
 for Layer:=0 to fDepth-1 do begin

  Prefix:='encoder.block.'+IntToStr(Layer)+'.layer.';
  Group:=Prefix+'0.SelfAttention.';
  Norm:=NormalizeRows(Hidden,Prefix+'0.layer_norm');
  Query:=Convolve(Norm,Group+'q',AttentionWidth,1,1,false);
  Key:=Convolve(Norm,Group+'k',AttentionWidth,1,1,false);
  Value:=Convolve(Norm,Group+'v',AttentionWidth,1,1,false);
  Active:=AttentionRows(Query,Key,Value,fHeads,false,Bias);
  Branch:=Convolve(Active,Group+'o',fWidth,1,1,false);
  for Index:=0 to high(Hidden.Values) do begin
   Hidden.Values[Index]:=Hidden.Values[Index]+Branch.Values[Index];
  end;

  Group:=Prefix+'1.DenseReluDense.';
  Norm:=NormalizeRows(Hidden,Prefix+'1.layer_norm');
  Active:=Convolve(Norm,Group+'wi_0',fIntermediate,1,1,false);
  Gate:=Convolve(Norm,Group+'wi_1',fIntermediate,1,1,false);
  for Index:=0 to high(Active.Values) do begin
   Active.Values[Index]:=GemmaGELU(Active.Values[Index])*Gate.Values[Index];
  end;
  Branch:=Convolve(Active,Group+'wo',fWidth,1,1,false);
  for Index:=0 to high(Hidden.Values) do begin
   Hidden.Values[Index]:=Hidden.Values[Index]+Branch.Values[Index];
  end;

 end;

 Norm:=NormalizeRows(Hidden,'encoder.final_layer_norm');
 result:=Norm.Values;

end;

end.
