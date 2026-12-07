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
unit PasLLM.Music.Input;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Arch.ACEStep.LM.Grammar;

function MusicLower(const aText:TPasLLMUTF8String;const aTrim:boolean):TPasLLMUTF8String;
function MusicQwenTokens(const aVocabulary:TPasLLMBPEVocabulary;const aText:TPasLLMUTF8String;
                         const aLimit:TPasLLMInt32):TPasLLMInt32DynamicArray;
function MusicTokens(const aVocabulary:TPasLLMBPEVocabulary;const aText:TPasLLMUTF8String;
                     const aLimit:TPasLLMInt32;const aFinalLF:boolean;const aOrdinaryOnly:boolean=false):TPasLLMInt32DynamicArray;
function HeartTextTokens(const aVocabulary:TPasLLMBPEVocabulary;const aText:TPasLLMUTF8String;
                        const aLimit:TPasLLMInt32):TPasLLMInt32DynamicArray;
function MuLaCoverStyleTokens(const aVocabulary:TPasLLMBPEVocabulary;const aText:TPasLLMUTF8String):TPasLLMInt32DynamicArray;
function ACEStepMetadataPrompt(const aVocabulary:TPasLLMBPEVocabulary;const aCaption,aLyrics:TPasLLMUTF8String):TPasLLMInt32DynamicArray;
function ACEStepCodesPrompt(const aVocabulary:TPasLLMBPEVocabulary;const aCaption,aLyrics,aThought:TPasLLMUTF8String;
                            const aNegative:boolean):TPasLLMInt32DynamicArray;
function LoadSilence(const aFile:string;const aFrames:TPasLLMInt32):TPasLLMFloatDynamicArray;
function MusicModelDirectory(const aRoots,aComponent,aOrganization:string):string;
function YuE2Directory(const aRoot,aModel:string):string;
function YuE2TextPrefix(const aVocabulary:TPasLLMBPEVocabulary;const aPlan:string;
                        const aCaption,aLyrics:TPasLLMUTF8String;const aNegative:boolean):TPasLLMInt32DynamicArray;

implementation

uses SysUtils,Classes,Math,FLRE,PUCU,
     {$ifdef fpc}Zipper,{$else}System.Zip,System.IOUtils,{$endif}
     PasLLM.Arch.ACEStep.VAE,PasLLM.Arch.YuE2;

// Unicode Final_Sigma ignores these characters between a sigma and a cased letter.
function CaseIgnorable(const aChar:TPUCUUTF32Char):boolean;
begin

 case PUCUUnicodeGetCategoryFromTable(aChar) of
  PUCUUnicodeCategoryMn,PUCUUnicodeCategoryMe,PUCUUnicodeCategoryCf,PUCUUnicodeCategoryLm,PUCUUnicodeCategorySk:begin
   result:=true;
  end;
  else begin
   case aChar of
    $27,$2e,$3a,$b7,$387,$55f,$5f4,$2018,$2019,$2024,$2027,$fe13,$fe52,$fe55,$ff07,$ff0e,$ff1a:begin
     result:=true;
    end;
    else begin
     result:=false;
    end;
   end;
  end;
 end;

end;

function Cased(const aChar:TPUCUUTF32Char):boolean;
begin

 case PUCUUnicodeGetCategoryFromTable(aChar) of
  PUCUUnicodeCategoryLu,PUCUUnicodeCategoryLl,PUCUUnicodeCategoryLt:begin
   result:=true;
  end;
  else begin
   case aChar of
    $aa,$ba,$2160..$217f,$24b6..$24e9,$1f130..$1f149,$1f150..$1f169,$1f170..$1f189:begin
     result:=true;
    end;
    else begin
     result:=false;
    end;
   end;
  end;
 end;

end;

function MusicLower(const aText:TPasLLMUTF8String;const aTrim:boolean):TPasLLMUTF8String;
var Input,Output:TPUCUUTF32String;
    Index,Look,Count,First,Stop:TPasLLMSizeInt;
    Ch:TPUCUUTF32Char;
    AfterLetter:boolean;

 function White(const aChar:TPUCUUTF32Char):boolean;
 begin
  result:=PUCUUnicodeIsWhiteSpace(aChar) or ((aChar>=$1c) and (aChar<=$1f));
 end;

begin

 if not PUCUUTF8Validate(aText) then begin
  raise EArgumentException.Create('Invalid UTF-8 in music prompt');
 end;

 Input:=PUCUUTF8ToUTF32(aText);
 First:=0;
 Stop:=length(Input);
 if aTrim then begin
  while (First<Stop) and White(Input[First]) do begin
   inc(First);
  end;
  while (Stop>First) and White(Input[Stop-1]) do begin
   dec(Stop);
  end;
 end;

 // Apply the locale-independent full lowercase mapping used by both reference pipelines.
 Count:=Stop-First;
 for Index:=First to Stop-1 do begin
  if Input[Index]=$130 then begin
   inc(Count);
  end;
 end;

 SetLength(Output,Count);
 Count:=0;
 AfterLetter:=false;
 for Index:=First to Stop-1 do begin

  Ch:=Input[Index];
  case Ch of
   $130:begin
    Output[Count]:=ord('i');
    inc(Count);
    Output[Count]:=$307;
   end;
   $3a3:begin
    Look:=Index+1;
    while (Look<Stop) and CaseIgnorable(Input[Look]) do begin
     inc(Look);
    end;
    if AfterLetter and ((Look=Stop) or (not Cased(Input[Look]))) then begin
     Output[Count]:=$3c2;
    end else begin
     Output[Count]:=$3c3;
    end;
   end;
   else begin
    Output[Count]:=PUCUUnicodeToLower(Ch);
   end;
  end;

  inc(Count);
  if not CaseIgnorable(Ch) then begin
   AfterLetter:=Cased(Ch);
  end;

 end;

 result:=PUCUUTF32ToUTF8(Output);

end;

// Format the caption and lyrics for the metadata language model.
function ACEStepMetadataPrompt(const aVocabulary:TPasLLMBPEVocabulary;const aCaption,aLyrics:TPasLLMUTF8String):TPasLLMInt32DynamicArray;
// Tokenizer context limit for the input prompt.
const Context=40960;
      MetadataBudget=256;
var StartID,EndID,LF:TPasLLMInt32;
    Header,UserText,Assistant:TPasLLMInt32DynamicArray;
begin

 // Insert chat control IDs between independently tokenized message bodies.
 StartID:=aVocabulary.Token('<|im_start|>');
 EndID:=aVocabulary.Token('<|im_end|>');
 LF:=aVocabulary.Token(#10);
 Header:=MusicTokens(aVocabulary,(((('system'+#10)+'# Instruction')+#10)+'Generate audio semantic tokens based on the given conditions:')+#10#10,Context,false,true);
 Assistant:=MusicTokens(aVocabulary,'assistant'+#10,Context,false,true);

 // Reserve the role markers and the model's metadata output before tokenizing the lyrics.
 UserText:=MusicTokens(aVocabulary,(((((((('user'+#10)+'# Caption')+#10)+aCaption)+#10#10)+'# Lyric')+#10)+aLyrics)+#10,
                       (((Context-MetadataBudget)-length(Header))-length(Assistant))-7,false,true);
 result:=Concat([StartID],Header,[EndID,LF,StartID],UserText,[EndID,LF,StartID],Assistant);

end;

// Format the caption, lyrics and the reasoning for the audio-code phase of the language model. The assistant turn
// stays open behind the reasoning so that the model continues with the codes; the unconditional branch replaces the
// user turn and leaves the reasoning empty.
function ACEStepCodesPrompt(const aVocabulary:TPasLLMBPEVocabulary;const aCaption,aLyrics,aThought:TPasLLMUTF8String;
                            const aNegative:boolean):TPasLLMInt32DynamicArray;
// Tokenizer context limit for the input prompt.
const Context=40960;
var StartID,EndID,LF,ThinkID,ThinkEndID:TPasLLMInt32;
    Header,UserText,Assistant,Thought,Separator:TPasLLMInt32DynamicArray;
begin

 // Insert chat and reasoning control IDs between independently tokenized message bodies.
 StartID:=aVocabulary.Token('<|im_start|>');
 EndID:=aVocabulary.Token('<|im_end|>');
 ThinkID:=aVocabulary.Token('<think>');
 ThinkEndID:=aVocabulary.Token('</think>');
 LF:=aVocabulary.Token(#10);
 Header:=MusicTokens(aVocabulary,(((('system'+#10)+'# Instruction')+#10)+'Generate audio semantic tokens based on the given conditions:')+#10#10,Context,false,true);
 Assistant:=MusicTokens(aVocabulary,'assistant'+#10,Context,false,true);
 Separator:=MusicTokens(aVocabulary,#10#10,Context,false,true);

 // The conditional branch carries the caption, the lyrics and the metadata as reasoning.
 if aNegative then begin
  UserText:=MusicTokens(aVocabulary,('user'+#10)+'NO USER INPUT',Context,false,true);
  Thought:=Separator;
 end else begin
  UserText:=MusicTokens(aVocabulary,(((((((('user'+#10)+'# Caption')+#10)+aCaption)+#10#10)+'# Lyric')+#10)+aLyrics)+#10,
                        Context,false,true);
  Thought:=MusicTokens(aVocabulary,(#10+aThought)+#10,Context,false,true);
 end;

 result:=Concat([StartID],Header,[EndID,LF,StartID],UserText,[EndID,LF,StartID],Assistant,[ThinkID],Thought,[ThinkEndID],Separator);

end;

// Build the style and lyric prefix for YuE2 token generation.
function YuE2TextPrefix(const aVocabulary:TPasLLMBPEVocabulary;const aPlan:string;
                        const aCaption,aLyrics:TPasLLMUTF8String;const aNegative:boolean):TPasLLMInt32DynamicArray;
var Text:TPasLLMUTF8String;
begin

 if aPlan='off' then begin
  Text:='Generate music with codec tokens from the given conditions.';
 end else if aPlan='melody' then begin
  Text:='Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.';
 end else if aPlan='full' then begin
  Text:='Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.';
 end else begin
  raise EArgumentException.Create('Expected --plan=off, melody or full');
 end;

 // The positive prefix includes both conditions and opens the score.
 if not aNegative then begin
  Text:=((((((((Text+#10)+'[Tags]')+#10)+aCaption)+#10)+'[Lyrics]')+#10)+aLyrics)+#10;
 end;

 if aNegative and (aPlan='off') then begin
  result:=Concat([YuE2EOD],MusicTokens(aVocabulary,Text,YuE2Context,false,true),[YuE2MusicStart]);
 end else begin
  result:=Concat([YuE2EOD],MusicTokens(aVocabulary,Text,YuE2Context,false,true),[YuE2ABCStart]);
 end;

end;

// Find the folder of a model component in a list of roots separated by semicolons. A root may hold the component
// as a subfolder, be the component itself, be its model folder in a Hugging Face cache (resolved through refs/main),
// be a snapshot of that folder, or be the cache itself. The first match wins; empty for none.
function MusicModelDirectory(const aRoots,aComponent,aOrganization:string):string;
var Roots:TStringList;
    Index:TPasLLMInt32;
    Root,Snapshot:string;

 // The snapshot a model folder of the cache points to, empty where the folder is none.
 function CacheSnapshot(const aFolder:string):string;
 var Lines:TStringList;
     Revision:string;
 begin

  result:='';
  if not FileExists(((IncludeTrailingPathDelimiter(aFolder)+'refs')+PathDelim)+'main') then begin
   exit;
  end;

  Revision:='';
  Lines:=TStringList.Create;
  try
   try
    Lines.LoadFromFile(((IncludeTrailingPathDelimiter(aFolder)+'refs')+PathDelim)+'main');
    Revision:=Trim(Lines.Text);
   except
    Revision:='';
   end;
  finally
   FreeAndNil(Lines);
  end;

  if ((Revision<>'') and (ExtractFileName(Revision)=Revision)) and
     DirectoryExists(((IncludeTrailingPathDelimiter(aFolder)+'snapshots')+PathDelim)+Revision) then begin
   result:=((IncludeTrailingPathDelimiter(aFolder)+'snapshots')+PathDelim)+Revision;
  end;

 end;

 // The name of the model a folder stands for: its own, or that of its repository for a snapshot of the cache.
 function ModelName(const aFolder:string):string;
 var Parent,Rest:string;
     Separator:TPasLLMInt32;
 begin

  result:=ExtractFileName(aFolder);
  Parent:=ExtractFileDir(aFolder);
  if ExtractFileName(Parent)='snapshots' then begin
   result:=ExtractFileName(ExtractFileDir(Parent));
  end;

  // A model folder of the cache is named models--<organization>--<model>.
  if Pos('models--',result)=1 then begin
   Rest:=copy(result,9,MaxInt);
   Separator:=Pos('--',Rest);
   if Separator>0 then begin
    result:=copy(Rest,Separator+2,MaxInt);
   end;
  end;

 end;

begin

 result:='';
 Roots:=TStringList.Create;
 try

  Roots.Delimiter:=';';
  Roots.StrictDelimiter:=true;
  Roots.DelimitedText:=aRoots;

  for Index:=0 to Roots.Count-1 do begin

   Root:=ExcludeTrailingPathDelimiter(Trim(Roots[Index]));
   if Root='' then begin
    continue;
   end;

   // A model folder of the cache stands for its snapshot.
   Snapshot:=CacheSnapshot(Root);
   if Snapshot<>'' then begin
    Root:=Snapshot;
   end;

   // The component below the root, or the root itself.
   if DirectoryExists((Root+PathDelim)+aComponent) then begin
    result:=(Root+PathDelim)+aComponent;
    exit;
   end;
   if SameText(ModelName(Root),aComponent) then begin
    result:=Root;
    exit;
   end;

   // The root as the cache, holding the model folder of the organization.
   Snapshot:=CacheSnapshot((((Root+PathDelim)+'models--')+aOrganization)+('--'+aComponent));
   if Snapshot<>'' then begin
    result:=Snapshot;
    exit;
   end;

  end;

 finally
  FreeAndNil(Roots);
 end;

end;

// Locate the requested YuE2 model files.
function YuE2Directory(const aRoot,aModel:string):string;
var Cache,Repo,Revision:string;
    Lines:TStringList;
begin

 // An explicit model root takes precedence over the local Hugging Face cache; a list of roots finds the model in
 // any of them, and names the first one where it is in none.
 if aRoot<>'' then begin
{ result:=IncludeTrailingPathDelimiter(aRoot)+aModel;}
  result:=MusicModelDirectory(aRoot,aModel,'m-a-p');
  if result='' then begin
   result:=IncludeTrailingPathDelimiter(aRoot)+aModel;
  end;
 end else begin

  Cache:=GetEnvironmentVariable('HF_HUB_CACHE');

  if Cache='' then begin

   Cache:=GetEnvironmentVariable('HF_HOME');

   if Cache='' then begin
    Cache:=IncludeTrailingPathDelimiter({$ifdef fpc}GetUserDir{$else}TPath.GetHomePath{$endif})+'.cache/huggingface';
   end;

   Cache:=IncludeTrailingPathDelimiter(Cache)+'hub';

  end;

  // Resolve the cached main revision without network access.
  Repo:=(IncludeTrailingPathDelimiter(Cache)+'models--m-a-p--')+aModel;
  Lines:=TStringList.Create;

  try
   Lines.LoadFromFile(Repo+'/refs/main');
   Revision:=Trim(Lines.Text);
  finally
   FreeAndNil(Lines);
  end;

  if (length(Revision)<>40) or (ExtractFileName(Revision)<>Revision) then begin
   raise EReadError.Create('Invalid cached revision for '+aModel);
  end;

  result:=(Repo+'/snapshots/')+Revision;

 end;

 if not FileExists(result+'/model.safetensors') then begin
  raise EFileNotFoundException.Create((('Missing '+aModel)+' weights under ')+result);
 end;

end;

function SplitMusicTokens(const aVocabulary:TPasLLMBPEVocabulary;const aText:TPasLLMUTF8String;
                          const aLimit:TPasLLMInt32;const aFinalLF,aOrdinaryOnly,aLlama:boolean):TPasLLMInt32DynamicArray;
// The checkpoint uses Unicode White_Space, including NEXT LINE and excluding zero-width space.
const WhiteSpace='\p{Z}\x09-\x0d\x{85}';
      BeforeDigits='(?i:''s|''t|''re|''ve|''m|''ll|''d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}';
      AfterDigits='| ?[^'+WhiteSpace+'\p{L}\p{N}]+[\r\n]*|['+WhiteSpace+']*[\r\n]+|(['+WhiteSpace+']+)';
var Normalized:TPasLLMUTF8String;
    Pattern:TFLRE;
    Captures:TFLRECaptures;
    Position,CountBytes,LastSpace:TPasLLMSizeInt;
    IDs:TPasLLMInt32DynamicArray;
    Count,Take,ContentLimit,EndToken:TPasLLMInt32;
begin

 if (aLimit<1) or (not PUCUUTF8Validate(aText)) then begin
  raise EArgumentException.Create('Invalid UTF-8 in music prompt');
 end;

 result:=nil;
 SetLength(result,aLimit);
 Count:=0;
 ContentLimit:=aLimit;

 if not aOrdinaryOnly then begin
  dec(ContentLimit);
 end;

 if aLlama then begin
  Normalized:=aText;
  Pattern:=TFLRE.Create(BeforeDigits+'{1,3}'+AfterDigits,[rfUTF8]);
 end else begin
  Normalized:=PUCUUTF8Normalize(aText,true);
  Pattern:=TFLRE.Create(BeforeDigits+AfterDigits,[rfUTF8]);
 end;

 try

  Position:=1;

  while (Position<=length(Normalized)) and ((Count<ContentLimit) or aOrdinaryOnly) do begin

   if not Pattern.Match(Normalized,Captures,Position) then begin
    raise EConvertError.Create('Could not split the music prompt');
   end;
   if (Captures[0].Start<>Position) or (Captures[0].Length<=0) then begin
    raise EConvertError.Create('Incomplete music pre-token');
   end;

   // The whitespace lookahead leaves the final scalar available as the next word's prefix.
   CountBytes:=Captures[0].Length;
   if (Captures[1].Length>0) and ((Position+CountBytes)<=length(Normalized)) then begin
    LastSpace:=(Position+CountBytes)-1;
    while (ord(Normalized[LastSpace]) and $c0)=$80 do begin
     dec(LastSpace);
    end;

    if LastSpace>Position then begin
     CountBytes:=LastSpace-Position;
    end;
   end;

   IDs:=aVocabulary.EncodePiece(copy(Normalized,Position,CountBytes));
   inc(Position,CountBytes);
   Take:=min(length(IDs),ContentLimit-Count);

   if aOrdinaryOnly and (Take<length(IDs)) then begin
    raise EArgumentException.Create('Music prompt exceeds the model context');
   end;

   if Take>0 then begin
    Move(IDs[0],result[Count],Take*SizeOf(TPasLLMInt32));
    inc(Count,Take);
   end;

  end;

 finally
  FreeAndNil(Pattern);
 end;

 // YuE2 supplies its own protocol markers around ordinary text and ABC tokens.
 if aOrdinaryOnly then begin
  SetLength(result,Count);
  exit;
 end;

 // Both ACE-Step branches end with the special token. The caption template also emits a line feed.
 EndToken:=aVocabulary.Token('<|endoftext|>');

 if Count<ContentLimit then begin
  result[Count]:=EndToken;
  inc(Count);
 end;

 if aFinalLF and (Count<ContentLimit) then begin
  result[Count]:=aVocabulary.Token(#10);
  inc(Count);
 end;

 // The embedding tokenizer's postprocessor appends EOS even when the template was truncated.
 result[Count]:=EndToken;
 SetLength(result,Count+1);

end;

function MusicTokens(const aVocabulary:TPasLLMBPEVocabulary;const aText:TPasLLMUTF8String;
                     const aLimit:TPasLLMInt32;const aFinalLF,aOrdinaryOnly:boolean):TPasLLMInt32DynamicArray;
begin
 result:=SplitMusicTokens(aVocabulary,aText,aLimit,aFinalLF,aOrdinaryOnly,false);
end;

function MusicTokensWithLiterals(const aVocabulary:TPasLLMBPEVocabulary;const aText:TPasLLMUTF8String;
                                const aLimit,aFirstLiteral:TPasLLMInt32;const aLlama:boolean):TPasLLMInt32DynamicArray;
var First,Next,Stop:TPasLLMSizeInt;
    Token:TPasLLMInt32;
    IDs:TPasLLMInt32DynamicArray;

 procedure Ordinary(const aStop:TPasLLMSizeInt);
 begin
  if aStop>First then begin
   IDs:=Concat(IDs,SplitMusicTokens(aVocabulary,copy(aText,First,aStop-First),aLimit-length(IDs),false,true,aLlama));
  end;
 end;

begin

 // Both released tokenizers extract angle-bracketed literals before the byte-level split.
 IDs:=nil;
 First:=1;
 Next:=1;
 while Next<length(aText) do begin

  if aText[Next]='<' then begin
   Stop:=Next+1;
   while (Stop<=length(aText)) and (aText[Stop]<>'>') and (aText[Stop]<>'<') do begin
    inc(Stop);
   end;

   if (Stop<=length(aText)) and (aText[Stop]='>') and
      aVocabulary.TryToken(copy(aText,Next,(Stop+1)-Next),Token) and (Token>=aFirstLiteral) then begin

    Ordinary(Next);
    if length(IDs)>=aLimit then begin
     raise EArgumentException.Create('Music prompt exceeds the model context');
    end;

    IDs:=Concat(IDs,[Token]);
    Next:=Stop+1;
    First:=Next;
    continue;

   end;
  end;

  inc(Next);

 end;

 Ordinary(length(aText)+1);
 result:=IDs;

end;

function HeartTextTokens(const aVocabulary:TPasLLMBPEVocabulary;const aText:TPasLLMUTF8String;
                        const aLimit:TPasLLMInt32):TPasLLMInt32DynamicArray;
begin
 result:=MusicTokensWithLiterals(aVocabulary,aText,aLimit,128000,true);
end;

function MusicQwenTokens(const aVocabulary:TPasLLMBPEVocabulary;const aText:TPasLLMUTF8String;
                         const aLimit:TPasLLMInt32):TPasLLMInt32DynamicArray;
begin
 result:=MusicTokensWithLiterals(aVocabulary,aText,aLimit,151643,false);
end;

function MuLaCoverStyleTokens(const aVocabulary:TPasLLMBPEVocabulary;const aText:TPasLLMUTF8String):TPasLLMInt32DynamicArray;
begin
 result:=Concat(MusicQwenTokens(aVocabulary,aText,8191),[aVocabulary.Token('<|endoftext|>')]);
end;

// Reads the reference silence latents from the checkpoint archive.
type { TPasLLMSilenceArchive }
     TPasLLMSilenceArchive=class({$ifdef fpc}TUnZipper{$else}TObject{$endif})
      private
       fStorage:TMemoryStream;
       {$ifdef fpc}
       procedure OpenStorage(aSender:TObject;var aStream:TStream;aItem:TFullZipFileEntry);
       procedure CloseStorage(aSender:TObject;var aStream:TStream;aItem:TFullZipFileEntry);
       {$else}
       fZip:TZipFile;
       {$endif}
       procedure ReadMember(const aName:string;const aLimit:TPasLLMInt32);
       function ReadText(const aName:string):RawByteString;
      public
       constructor Create(const aFile:string);
       destructor Destroy; override;
     end;

{ TPasLLMSilenceArchive }

constructor TPasLLMSilenceArchive.Create(const aFile:string);
begin

 inherited Create;
 fStorage:=TMemoryStream.Create;

 {$ifdef fpc}
 OnCreateStream:=OpenStorage;
 OnDoneStream:=CloseStorage;
 FileName:=aFile;
 Examine;
 {$else}
 fZip:=TZipFile.Create;
 fZip.Open(aFile,zmRead);
 {$endif}

end;

destructor TPasLLMSilenceArchive.Destroy;
begin
 {$ifndef fpc}
 FreeAndNil(fZip);
 {$endif}
 FreeAndNil(fStorage);
 inherited Destroy;
end;

{$ifdef fpc}
procedure TPasLLMSilenceArchive.OpenStorage(aSender:TObject;var aStream:TStream;aItem:TFullZipFileEntry);
begin
 aStream:=fStorage;
end;

procedure TPasLLMSilenceArchive.CloseStorage(aSender:TObject;var aStream:TStream;aItem:TFullZipFileEntry);
begin
 aStream:=nil;
end;
{$endif}

// Read the named member of the silence latent archive.
procedure TPasLLMSilenceArchive.ReadMember(const aName:string;const aLimit:TPasLLMInt32);
var Index:TPasLLMInt32;
    {$ifdef fpc}
    Entry:TFullZipFileEntry;
    {$else}
    Bytes:TBytes;
    {$endif}
begin

 {$ifdef fpc}
 for Index:=0 to Entries.Count-1 do begin

  Entry:=Entries[Index];

  if Entry.ArchiveFileName=aName then begin

   if (Entry.Size<=0) or (Entry.Size>aLimit) then begin
    raise EReadError.Create('Unexpected size of '+aName);
   end;

   fStorage.Clear;
   UnZipFile(aName);
   exit;

  end;

 end;

 raise EReadError.Create((('Missing '+aName)+' in ')+FileName);
 {$else}
 Index:=fZip.IndexOf(aName);

 if Index<0 then begin
  raise EReadError.Create('Missing '+aName);
 end;

 if (fZip.FileInfo[Index].UncompressedSize=0) or (fZip.FileInfo[Index].UncompressedSize>TPasLLMUInt32(aLimit)) then begin
  raise EReadError.Create('Unexpected size of '+aName);
 end;

 fZip.Read(Index,Bytes);
 fStorage.Clear;
 fStorage.WriteBuffer(Bytes[0],length(Bytes));
 {$endif}

end;

function TPasLLMSilenceArchive.ReadText(const aName:string):RawByteString;
begin
 ReadMember(aName,4096);
 SetString(result,PAnsiChar(fStorage.Memory),fStorage.Size);
end;

// Read the dimensions of the single contiguous tensor from the torch.save protocol 2 descriptor.
function SilenceFrames(const aDescriptor:RawByteString):TPasLLMInt32;
var Offset,Channels,Frames:TPasLLMInt32;

 function NextByte:TPasLLMInt32;
 begin
  if Offset>=length(aDescriptor) then begin
   raise EReadError.Create('Truncated silence tensor descriptor');
  end;

  inc(Offset);
  result:=ord(aDescriptor[Offset]);
 end;

 function ReadInteger:TPasLLMInt32;
 var Count,Index:TPasLLMInt32;
 begin

  case NextByte of
   ord('K'):begin
    Count:=1;
   end;
   ord('M'):begin
    Count:=2;
   end;
   ord('J'):begin
    Count:=4;
   end;
   else begin
    raise EReadError.Create('Expected an integer in the silence tensor descriptor');
   end;
  end;

  result:=0;
  for Index:=0 to Count-1 do begin
   result:=result or (NextByte shl (Index*8));
  end;

 end;

begin

 Offset:=Pos((('ctorch'+#10)+'FloatStorage')+#10,aDescriptor);

 if Offset>0 then begin
  Offset:=Pos('Q',aDescriptor,Offset);
 end;

 if Offset=0 then begin
  raise EReadError.Create('Expected a persistent FP32 silence tensor storage');
 end;

 // BINPERSID is followed by the storage offset, shape tuple, memo index and strides.
 if (ReadInteger<>0) or (ReadInteger<>1) then begin
  raise EReadError.Create('Expected a single silence tensor at storage offset zero');
 end;

 Channels:=ReadInteger;
 Frames:=ReadInteger;

 if (((Channels<>PasLLMVAELatentChannels) or (Frames<=0)) or (Frames>(high(TPasLLMInt32) div (Channels*4)))) or
    (NextByte<>$87) then begin
  raise EReadError.Create('Invalid silence tensor shape');
 end;

 case NextByte of
  ord('q'):begin
   inc(Offset);
  end;
  ord('r'):begin
   inc(Offset,4);
  end;
  else begin
   raise EReadError.Create('Unsupported silence tensor descriptor');
  end;
 end;

 if (((ReadInteger<>(Frames*Channels)) or (ReadInteger<>Frames)) or (ReadInteger<>1)) or (NextByte<>$87) then begin
  raise EReadError.Create('Expected a contiguous channel-major silence tensor');
 end;

 result:=Frames;

end;

// Read the stored silence latents for music generation.
function LoadSilence(const aFile:string;const aFrames:TPasLLMInt32):TPasLLMFloatDynamicArray;
// Latent channels in each audio frame.
const Channels=PasLLMVAELatentChannels;
var Archive:TPasLLMSilenceArchive;
    Frames,Frame,Channel:TPasLLMInt32;
    Planar:PPasLLMFloatArray;
begin

 result:=nil;
 Archive:=TPasLLMSilenceArchive.Create(aFile);

 try

  // Read the official little-endian tensor without executing pickle or extracting files to disk.
  if Archive.ReadText('silence_latent/byteorder')<>'little' then begin
   raise EReadError.Create('Expected little-endian silence storage');
  end;

  Frames:=SilenceFrames(Archive.ReadText('silence_latent/data.pkl'));

  if (aFrames<1) or (aFrames>Frames) then begin
   raise EArgumentException.Create('Duration exceeds the ACE-Step silence tensor');
  end;

  // Transpose the required prefix from channel-major storage into acoustic frames.
  Archive.ReadMember('silence_latent/data/0',(Frames*Channels)*SizeOf(TPasLLMFloat));

  if Archive.fStorage.Size<>((Frames*Channels)*SizeOf(TPasLLMFloat)) then begin
   raise EReadError.Create('Incomplete silence tensor');
  end;

  Planar:=Archive.fStorage.Memory;
  SetLength(result,aFrames*Channels);

  for Frame:=0 to aFrames-1 do begin
   for Channel:=0 to Channels-1 do begin
    result[(Frame*Channels)+Channel]:=Planar^[(Channel*Frames)+Frame];
   end;
  end;

 finally
  FreeAndNil(Archive);
 end;

end;

end.
