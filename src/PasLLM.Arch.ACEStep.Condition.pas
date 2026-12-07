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
unit PasLLM.Arch.ACEStep.Condition;
{$i PasLLM.inc}

interface

uses SysUtils,Classes,PasMP,PasLLM.Types,PasLLM.Tensor,PasLLM.SafeTensors,PasLLM.Backend,PasLLM.Arch.ACEStep.Condition.Layers,
     PasLLM.Arch.Qwen3.Stack;

type TPasLLMCondOutput=record
      HiddenStates:TPasLLMFloatDynamicArray;
      AttentionMask:TPasLLMInt32DynamicArray;
      TimbreMask:TPasLLMInt32DynamicArray;
     end;
     PPasLLMCondOutput=^TPasLLMCondOutput;

     // Builds lyric, caption and timbre conditioning for the diffusion decoder.
     { TPasLLMACEStepCondition }
     TPasLLMACEStepCondition=class(TPasLLMQwen3Stack)
      private
       fText:TPasLLMSafeTensorsCheckpoint;
       fEmbeddingStream:TFileStream;
       fTimbrePoolingToken:boolean;
      public
       // Takes ownership of the execution layers and the optional independent CPU comparison layers.
       constructor Create(const aTextFile,aEncoderFile:string;const aLayers:TPasLLMCondLayers;const aComparison:TPasLLMCondLayers=nil;
                          const aDeviceLayers:TPasLLMInt32=TPasLLMOffload.AllLayers);
       destructor Destroy; override;
       // Each reference is a frame-major sequence of 64-channel acoustic latents for the same song.
       function Encode(const aCaptionIDs,aCaptionMask,aLyricIDs,aLyricMask:TPasLLMInt32DynamicArray;
                       const aReferences:TPasLLMFloatDynamicArrayDynamicArray;const aTrace:TPasLLMCondTrace=nil):TPasLLMCondOutput;
       function EncodeStates(const aCaption,aLyrics:TPasLLMFloatDynamicArray;const aCaptionMask,aLyricMask:TPasLLMInt32DynamicArray;
                             const aReferences:TPasLLMFloatDynamicArrayDynamicArray;const aTrace:TPasLLMCondTrace=nil):TPasLLMCondOutput;
       class function ContextLatents(const aSource:TPasLLMFloatDynamicArray;
                                     const aChunkMask:TPasLLMInt32DynamicArray):TPasLLMFloatDynamicArray; static;
     end;

implementation

uses Math,PasLLM.Backend.CPU,PasLLM.Arch.ACEStep.VAE.Layers;

// Hidden dimensions of the text, lyric and timbre encoders.
const TextWidth=1024;
      EncoderWidth=2048;

// Verify the attention mask matches the expected sequence.
procedure CheckMask(const aMask:TPasLLMInt32DynamicArray;const aRows:TPasLLMSizeInt);
var Index:TPasLLMSizeInt;
begin

 if length(aMask)<>aRows then begin
  raise EArgumentException.Create('Conditioning mask length mismatch');
 end;

 // Check every position before using the mask as a binary selector.
 for Index:=0 to aRows-1 do begin
  if (aMask[Index]<>0) and (aMask[Index]<>1) then begin
   raise EArgumentException.Create('Conditioning mask must be binary');
  end;
 end;

end;

{ TPasLLMACEStepCondition }

// Open the text weights and choose the timbre pooling layout from the checkpoint.
constructor TPasLLMACEStepCondition.Create(const aTextFile,aEncoderFile:string;const aLayers:TPasLLMCondLayers;
                                           const aComparison:TPasLLMCondLayers;const aDeviceLayers:TPasLLMInt32);
var DecoderNorm:TPasLLMSafeTensorsTensor;
begin

 inherited Create(aEncoderFile,aLayers,aComparison,aDeviceLayers);

 // Both checkpoints store a special token. Only the XL architecture uses it when pooling timbre.
 DecoderNorm:=EncoderFile.Find('decoder.norm_out.weight');
 fTimbrePoolingToken:=(assigned(DecoderNorm) and (length(DecoderNorm.Shape)=1)) and (DecoderNorm.Shape[0]=2560);

 // A caller supplying text states directly can omit the separate embedding checkpoint.
 if aTextFile<>'' then begin
  fText:=TPasLLMSafeTensorsCheckpoint.Create(aTextFile);
  fEmbeddingStream:=TFileStream.Create(Parameter(fText,'embed_tokens.weight',[-1,TextWidth]).SafeTensors.FileName,fmOpenRead or fmShareDenyWrite);
 end;

end;

destructor TPasLLMACEStepCondition.Destroy;
begin
 FreeAndNil(fEmbeddingStream);
 FreeAndNil(fText);
 inherited Destroy;
end;

// Construct conditioning states from the caption, lyrics and reference audio.
function TPasLLMACEStepCondition.Encode(const aCaptionIDs,aCaptionMask,aLyricIDs,aLyricMask:TPasLLMInt32DynamicArray;
                                        const aReferences:TPasLLMFloatDynamicArrayDynamicArray;const aTrace:TPasLLMCondTrace):TPasLLMCondOutput;
var Text,Lyrics:TPasLLMFloatDynamicArray;
begin

 if not assigned(fText) then begin
  raise EArgumentException.Create('Token IDs require a Qwen3 embedding checkpoint');
 end;

 CheckMask(aCaptionMask,length(aCaptionIDs));
 CheckMask(aLyricMask,length(aLyricIDs));
 ModelLock.Acquire;

 try

  Text:=Embeddings(fText,fEmbeddingStream,aCaptionIDs);

  if assigned(aTrace) then begin
   aTrace('caption.text_encoder.embed_tokens',length(aCaptionIDs),TextWidth,Text);
  end;

  Text:=Stack(fText,'','caption.text_encoder.',Text,TextWidth,28,nil,true,aTrace);
  Lyrics:=Embeddings(fText,fEmbeddingStream,aLyricIDs);

  if assigned(aTrace) then begin
   aTrace('text_hidden_states',length(aCaptionIDs),TextWidth,Text);
   aTrace('lyrics.text_encoder.embed_tokens',length(aLyricIDs),TextWidth,Lyrics);
   aTrace('lyric_hidden_states',length(aLyricIDs),TextWidth,Lyrics);
  end;

 finally
  ModelLock.Release;
 end;

 // Combine the encoded token sequences with the reference audio.
 result:=EncodeStates(Text,Lyrics,aCaptionMask,aLyricMask,aReferences,aTrace);

end;

// Pack lyric, timbre and caption states with their attention masks.
function TPasLLMACEStepCondition.EncodeStates(const aCaption,aLyrics:TPasLLMFloatDynamicArray;const aCaptionMask,aLyricMask:TPasLLMInt32DynamicArray;
                                              const aReferences:TPasLLMFloatDynamicArrayDynamicArray;const aTrace:TPasLLMCondTrace):TPasLLMCondOutput;
var Text,Lyrics,Timbres,Frames,Special:TPasLLMFloatDynamicArray;
    Index,Pass,Written,Rows:TPasLLMInt32;

 procedure Emit(const aName:string;const aValues:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32);
 begin
  if assigned(aTrace) then begin
   aTrace(aName,length(aValues) div aWidth,aWidth,aValues);
  end;
 end;

 function Project(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
 begin
  result:=Stage(ExecutionFor(-1,28),EncoderFile,aName,TPasLLMCondStage.Project,aInput,nil,aWidth,EncoderWidth,nil,false,0);
  Emit(aName,result,EncoderWidth);
 end;

 // Copy conditioning rows and their masks into the packed encoder sequence.
 procedure Pack(const aValues:TPasLLMFloatDynamicArray;const aMask:TPasLLMInt32DynamicArray);
 var Row,Valid:TPasLLMInt32;
 begin

  for Row:=0 to (length(aValues) div EncoderWidth)-1 do begin

   Valid:=1;

   if length(aMask)>0 then begin
    Valid:=aMask[Row];
   end;

   if Valid=Pass then begin
    Move(aValues[TPasLLMSizeInt(Row)*EncoderWidth],result.HiddenStates[TPasLLMSizeInt(Written)*EncoderWidth],EncoderWidth*SizeOf(TPasLLMFloat));
    result.AttentionMask[Written]:=Valid;
    inc(Written);
   end;

  end;

 end;

begin

 result:=Default(TPasLLMCondOutput);
 CheckMask(aCaptionMask,length(aCaption) div TextWidth);
 CheckMask(aLyricMask,length(aLyrics) div TextWidth);

 if ((((length(aCaption)=0) or (length(aLyrics)=0)) or ((length(aCaption) mod TextWidth)<>0)) or ((length(aLyrics) mod TextWidth)<>0)) or
    (((TPasLLMInt64(length(aCaptionMask))+length(aLyricMask))+length(aReferences))>High(TPasLLMInt32)) then begin
  raise EArgumentException.Create('Invalid conditioning sequence lengths');
 end;

 ModelLock.Acquire;

 try

  Text:=Project('encoder.text_projector',aCaption,TextWidth);
  Lyrics:=Project('encoder.lyric_encoder.embed_tokens',aLyrics,TextWidth);
  Lyrics:=Stack(EncoderFile,'encoder.lyric_encoder.','encoder.lyric_encoder.',Lyrics,EncoderWidth,8,aLyricMask,false,aTrace);

  // XL pools a learned token at position zero. Turbo pools the first projected audio frame.
  if fTimbrePoolingToken then begin
   Special:=Parameter(EncoderFile,'encoder.timbre_encoder.special_token',[1,1,EncoderWidth]).ReadAsFloats;
  end;

  if length(aReferences)>0 then begin
   SetLength(Timbres,CondCount(length(aReferences),EncoderWidth));
  end;

  SetLength(result.TimbreMask,length(aReferences));

  for Index:=0 to length(aReferences)-1 do begin

   Frames:=Project('encoder.timbre_encoder.embed_tokens',aReferences[Index],64);

   if length(Special)>0 then begin
    Frames:=Concat(Special,Frames);
   end;

   Frames:=Stack(EncoderFile,'encoder.timbre_encoder.','encoder.timbre_encoder.',Frames,EncoderWidth,4,nil,false,aTrace);
   Move(Frames[0],Timbres[TPasLLMSizeInt(Index)*EncoderWidth],EncoderWidth*SizeOf(TPasLLMFloat));
   result.TimbreMask[Index]:=1;

  end;

  Emit('encoder.timbre_encoder',Timbres,EncoderWidth);

  // Stable partition preserves branch order among both the valid and the padded tokens.
  Rows:=(length(aCaptionMask)+length(aLyricMask))+length(aReferences);
  SetLength(result.HiddenStates,CondCount(Rows,EncoderWidth));
  SetLength(result.AttentionMask,Rows);
  Written:=0;

  for Pass:=1 downto 0 do begin
   Pack(Lyrics,aLyricMask);
   Pack(Timbres,result.TimbreMask);
   Pack(Text,aCaptionMask);
  end;

 finally
  ModelLock.Release;
 end;

end;

// Construct the decoder context from the source, mask and latent features.
class function TPasLLMACEStepCondition.ContextLatents(const aSource:TPasLLMFloatDynamicArray;
                                                      const aChunkMask:TPasLLMInt32DynamicArray):TPasLLMFloatDynamicArray;
var Row,Column,Rows:TPasLLMInt32;
    Offset:TPasLLMSizeInt;
begin

 if ((length(aSource) mod 64)<>0) or ((TPasLLMInt64(length(aSource)) div 64)>High(TPasLLMInt32)) then begin
  raise EArgumentException.Create('Invalid acoustic latent dimensions');
 end;

 CheckMask(aChunkMask,length(aSource));
 Rows:=length(aSource) div 64;
 result:=nil;
 SetLength(result,CondCount(Rows,128));

 for Row:=0 to Rows-1 do begin

  Offset:=TPasLLMSizeInt(Row)*128;
  Move(aSource[Offset div 2],result[Offset],64*SizeOf(TPasLLMFloat));

  for Column:=0 to 63 do begin
   result[(Offset+64)+Column]:=aChunkMask[(Offset div 2)+Column];
  end;

 end;

end;

end.
